"""两阶段货架检测器(离线版)。

逻辑移植自 YOLO-World/stream.py(逐函数对照):
  - 阶段1 YOLO-World 找瓶子: PROMPTS + BOTTLE_CLS 过滤 + 零食负提示词 IoU 抑制
  - 阶段2 DINOv2 参考图 + HSV 直方图加权认品牌: CLASS_FEATS / NEG_FEATS / MARGIN 0.05 / 颜色兜底
离线版与 stream.py 的差异(有意为之):
  - 用 predict 批量推理,不用 track;跟踪簿记(LABEL_CACHE/BLACKLIST/TRACK_NUM/迟滞)不移植,
    时间平滑改在 qa.py 做中值滤波
  - classify_batch 扩展返回 (brand, top1-top2 margin, via_color, neg_hit),供 QA 统计歧义率
"""
import os

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")  # 与 stream.py 一致

import cv2
import numpy as np
import timm
import torch
from ultralytics import YOLOWorld

# stream.py L34-36
PROMPTS = ["bottle", "clear glass bottle", "potato chips bag", "snack bag",
           "chip bag", "plastic snack packet"]
BOTTLE_CLS = {0, 1}
# stream.py L72
COLOR_W = 0.3
# stream.py L150 采信参考图的类间余量阈值(与 diag.py 判据一致)
MARGIN = 0.05

# stream.py L54-60
DINO_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
DINO_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def din_preprocess(crop_bgr):
    x = cv2.resize(crop_bgr, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    x = (x - DINO_MEAN) / DINO_STD
    return torch.from_numpy(x.transpose(2, 0, 1))


def color_hist(crop):
    h = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = (h[..., 1] > 40).astype(np.uint8)
    hist = cv2.calcHist([h], [0, 1], mask, [16, 8], [0, 180, 0, 256])
    return (hist / (hist.sum() + 1e-6)).flatten()


def color_sim(a, b):
    return float(np.minimum(a, b).sum())


# stream.py L113-126
def classify_by_color(crop):
    h, w = crop.shape[:2]
    c = crop[int(h * 0.3):int(h * 0.8), int(w * 0.25):int(w * 0.75)]
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    if np.mean(((H <= 10) | (H >= 170)) & (S > 100) & (V > 60)) > 0.10:
        return "coke"
    if np.mean((H >= 35) & (H <= 95) & (S > 150)) > 0.15:
        return "sprite"
    mH, mS = float(np.median(H)), float(np.median(S))
    if mS > 150 and 5 <= mH <= 30:
        return "fanta"
    return "glass"


def _overlap(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    iy = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = ix * iy
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / (union + 1e-9)


class TwoStageShelfDetector:
    def __init__(self, weights, refs_dir, refs_neg_dir, device="cuda"):
        self.device = device
        self.det = YOLOWorld(weights)
        self.det.set_classes(PROMPTS)
        self.din = timm.create_model("vit_small_patch14_dinov2", pretrained=True,
                                     img_size=224).eval().to(device)
        self.class_feats, self.class_names = {}, []
        for cls, feats in self._load_ref_groups(refs_dir):
            self.class_feats[cls] = feats
            self.class_names.append(cls)
        self.neg_feats = {c: f for c, f in self._load_ref_groups(refs_neg_dir)}
        if not self.class_names:
            print("警告: refs 为空, 分类退化为纯颜色规则(stream.py classify_by_color)")

    @staticmethod
    def _load_ref_groups(root):
        if not os.path.isdir(root):
            return []
        out = []
        for cls in sorted(os.listdir(root)):
            d = os.path.join(root, cls)
            if not os.path.isdir(d):
                continue
            files = [os.path.join(d, f) for f in sorted(os.listdir(d))
                     if f.lower().endswith((".jpg", ".jpeg", ".png"))]
            crops = [cv2.imread(p) for p in files]
            crops = [c for c in crops if c is not None]
            if crops:
                out.append((cls, (crops)))
        return out

    def _embed(self, crops):
        with torch.no_grad():
            f = self.din(torch.stack([din_preprocess(c) for c in crops]).to(self.device)).float()
            return f / f.norm(dim=-1, keepdim=True)

    def _precompute(self):
        # 参考图特征只算一次
        if not getattr(self, "_precomputed", False):
            self._cf = {c: (self._embed(crops), [color_hist(c) for c in crops])
                        for c, crops in self.class_feats.items()}
            self._nf = {c: (self._embed(crops), [color_hist(c) for c in crops])
                        for c, crops in self.neg_feats.items()}
            self._precomputed = True

    def classify_crops(self, crops):
        """stream.py classify_batch 的移植版, 逐框返回
        (brand_name, top1_top2_margin, via_color) 或 None(命中负参考=误检)。"""
        if not crops:
            return []
        self._precompute()
        feats = self._embed(crops)
        out = []
        for f, crop in zip(feats, crops):
            ch = color_hist(crop)
            if not self.class_names:
                out.append((classify_by_color(crop), 0.0, True))
                continue
            sims = {c: float((f @ rf.T).max()) + COLOR_W * max(color_sim(ch, h) for h in hs)
                    for c, (rf, hs) in self._cf.items()}
            ranked = sorted(sims.items(), key=lambda kv: -kv[1])
            if self._nf:
                neg = max(float((f @ rf.T).max()) + COLOR_W * max(color_sim(ch, h) for h in hs)
                          for rf, hs in self._nf.values())
                if neg > ranked[0][1]:
                    out.append(None)
                    continue
            margin = ranked[0][1] - ranked[1][1]
            if margin >= MARGIN:
                out.append((ranked[0][0], margin, False))
            else:
                out.append((classify_by_color(crop), margin, True))
        return out

    def detect_batch(self, frames, imgsz=1280, conf=0.2, iou=0.5):
        results = self.det.predict(list(frames), imgsz=imgsz, conf=conf, iou=iou, verbose=False)
        return [self._post(r, frame) for r, frame in zip(results, frames)]

    def detect_frame(self, frame, imgsz=1280, conf=0.2, iou=0.5):
        """单帧两阶段检测, 返回 box dict 列表:
        xyxy/det_conf/cls_idx/brand(brand名或None)/margin/via_color/neg_hit"""
        results = self.det.predict(frame, imgsz=imgsz, conf=conf, iou=iou, verbose=False)
        return self._post(results[0], frame)

    def _post(self, r, frame):
        all_boxes = [(list(map(float, b.xyxy[0])), float(b.conf[0]), int(b.cls[0]))
                     for b in r.boxes]
        rejected = [xy for xy, _, c in all_boxes if c not in BOTTLE_CLS]
        kept = []
        for xy, c_conf, cls_idx in all_boxes:
            if cls_idx not in BOTTLE_CLS:
                continue
            if any(_overlap(xy, rb) > 0.5 for rb in rejected):  # stream.py L238-241
                continue
            x1, y1, x2, y2 = (int(v) for v in xy)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
            if x2 - x1 < 4 or y2 - y1 < 4:
                continue
            kept.append({"xyxy": xy, "det_conf": c_conf, "cls_idx": cls_idx,
                         "crop": frame[y1:y2, x1:x2]})
        res = self.classify_crops([k["crop"] for k in kept])
        boxes = []
        for k, c in zip(kept, res):
            entry = {"xyxy": k["xyxy"], "det_conf": k["det_conf"], "cls_idx": k["cls_idx"]}
            if c is None:
                entry.update(brand=None, margin=1.0, via_color=False, neg_hit=True)
            else:
                entry.update(brand=c[0], margin=c[1], via_color=c[2], neg_hit=False)
            boxes.append(entry)
        return boxes
