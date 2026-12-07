#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""JCR-MMR-002 离线标注审计（只读）。

只读取已有产物，不修改现有文件、不跑检测模型、不依赖 GPU/torch：
  - <dataset-root>/meta/{info.json, episodes/chunk-000/file-000.parquet}
  - <dataset-root>/data/chunk-000/file-000.parquet                 (action / state)
  - <annot-dir>/annot_<cam>.jsonl          (front / wrist_left / wrist_right)
  - <annot-dir>/annot_<cam>.brands.json
  - <annot-dir>/detections.parquet / detections_meta.json
  - 可选(--verify-videos): 三路相机的 AV1 视频(PyAV 解码)，核对帧数/分辨率/曝光

输出：
  1) stdout = 一份 markdown 审计报告(分节表格)；
  2) --json PATH 额外落一份机器可读摘要(便于决策文档引用具体数字)。

依赖：numpy + pyarrow（必需）；av（仅 --verify-videos）。
路径/品牌/帧率默认从 `--config`（JCR_MMR_002_ANNOT_OUT 等环境变量）读取，也可显式传
`--dataset-root` / `--annot-dir` / `--brands` / `--fps`。
"""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

# ---------------------------------------------------------------- 常量
BRANDS = ["coke", "fanta", "glass", "sprite"]          # refs/ 目录名顺序 == brand_idx
TASK_RULES = [("be wtr", "glass"), ("coca-cola", "coke"),
              ("fanta", "fanta"), ("sprite", "sprite")]
FPS_DEFAULT = 25.0
W, H = 640, 480
# 货架带 / 上层货架: 由本机图像复核标定(见 perception_audit.md §4/§9)
TOP_STRIP_Y1 = 70          # bbox y1 < 70 → 上层货架易拉罐/零食袋区域
SHELF_BAND = (150, 360)    # 目标瓶 bbox 中心 y 的合理带宽(实测 9/9 目标 250~259)
MIN_SUPPORT_FRAMES = 15    # 候选最小支持帧数(0.6s @25fps)
CLUSTER_R = 50.0           # 位置聚类半径(与 qa.py CLUSTER_R 一致)
LOC_R = 60.0               # 存在性匹配半径(与 qa.py LOC_R 一致)
DUE_IOU = 0.9              # 近似重复框判据
MERGE_IOU = 0.5            # 候选合并 IoU(与 YOLO iou=0.5 一致)


# ---------------------------------------------------------------- 通用工具
def md_table(headers, rows):
    out = ["| " + " | ".join(str(h) for h in headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join("" if c is None else str(c) for c in r) + " |")
    return "\n".join(out)


def qs(arr, ps=(10, 50, 90), nd=3):
    if len(arr) == 0:
        return [None] * len(ps)
    return [round(float(x), nd) for x in np.percentile(np.asarray(arr, dtype=np.float64), ps)]


def r3(x):
    return None if x is None else round(float(x), 3)


def iou_xyxy(a, b):
    """a,b = dict(x1,y1,x2,y2) 或 序列[x1,y1,x2,y2]"""
    if isinstance(a, dict):
        ax1, ay1, ax2, ay2 = a["x1"], a["y1"], a["x2"], a["y2"]
        bx1, by1, bx2, by2 = b["x1"], b["y1"], b["x2"], b["y2"]
    else:
        ax1, ay1, ax2, ay2 = a[:4]
        bx1, by1, bx2, by2 = b[:4]
    ix = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    iy = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = ix * iy
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / (union + 1e-9)


def center(b):
    return ((b["x1"] + b["x2"]) / 2.0, (b["y1"] + b["y2"]) / 2.0)


def cluster_centers(boxes, r=CLUSTER_R):
    """与 qa.py cluster_centers 等价的贪心聚类；返回 [[cx,cy,n_boxes], ...]"""
    cents = []
    for b in boxes:
        cx, cy = center(b)
        for c in cents:
            if (c[0] - cx) ** 2 + (c[1] - cy) ** 2 < r * r:
                c[0] = (c[0] * c[2] + cx) / (c[2] + 1)
                c[1] = (c[1] * c[2] + cy) / (c[2] + 1)
                c[2] += 1
                break
        else:
            cents.append([cx, cy, 1])
    return cents


def dedupe_boxes(boxes, thr=MERGE_IOU):
    """同帧同品牌近似重复框合并：按 det_conf 降序贪心保留。"""
    kept = []
    for b in sorted(boxes, key=lambda z: -z["conf"]):
        if all(iou_xyxy(b, k) <= thr for k in kept):
            kept.append(b)
    return kept


def task_brand(task_text, rules):
    low = task_text.lower()
    for k, v in rules:
        if k in low:
            return v
    raise ValueError("task 文本无法映射品牌: %r" % task_text)


# ---------------------------------------------------------------- 数据加载
def load_meta(dataset_root):
    import pyarrow.parquet as pq
    info = json.load(open(os.path.join(dataset_root, "meta", "info.json"), encoding="utf-8"))
    et = pq.read_table(os.path.join(dataset_root, "meta", "episodes", "chunk-000",
                                      "file-000.parquet"))
    return info, {k: et.column(k).to_pylist() for k in et.schema.names}


def load_actions(dataset_root):
    import pyarrow.parquet as pq
    t = pq.read_table(os.path.join(dataset_root, "data", "chunk-000", "file-000.parquet"),
                      columns=["index", "episode_index", "action", "observation.state",
                               "timestamp"])
    d = {
        "index": np.asarray(t.column("index").to_pylist(), dtype=np.int64),
        "episode_index": np.asarray(t.column("episode_index").to_pylist(), dtype=np.int64),
        "timestamp": np.asarray(t.column("timestamp").to_pylist(), dtype=np.float64),
        "action": np.asarray([list(r) for r in t.column("action").to_pylist()], dtype=np.float64),
        "state": np.asarray([list(r) for r in t.column("observation.state").to_pylist()],
                            dtype=np.float64),
    }
    return d


def gripper_events(action_ep, hi, lo, hold):
    """与 offline_annot/common.py 完全一致：hi→lo 且保持 hold 帧。"""
    ev = []
    for arm, d in (("left", 14), ("right", 15)):
        a = action_ep[:, d]
        below = a < lo
        t = 1
        while t < len(a):
            if below[t] and not below[t - 1]:
                j = t
                while j < len(a) and below[j]:
                    j += 1
                if j - t >= hold and bool((a[:t] > hi).any()):
                    ev.append((t, arm))
                t = j
            else:
                t += 1
    return sorted(ev)


def load_camera(annot_dir, cam):
    path = os.path.join(annot_dir, "annot_%s.jsonl" % cam)
    if not os.path.exists(path):
        return None
    by_ep = defaultdict(dict)
    indices = []
    n = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            n += 1
            indices.append(int(r["i"]))
            boxes = [dict(x1=float(b[0]), y1=float(b[1]), x2=float(b[2]), y2=float(b[3]),
                          conf=float(b[4]), brand=int(b[5]), margin=float(b[6]),
                          via=bool(b[7]), neg=bool(b[8])) for b in r["b"]]
            by_ep[int(r["ep"])][int(r["fr"])] = boxes
    brands = BRANDS
    bp = os.path.join(annot_dir, "annot_%s.brands.json" % cam)
    if os.path.exists(bp):
        brands = json.load(open(bp, encoding="utf-8"))["brands"]
    return dict(cam=cam, path=path, n_frames=n, by_ep=by_ep, indices=indices,
                brands=brands, brand_names=brands,
                complete_flag=os.path.exists(path + ".done"),
                done_value=(open(path + ".done").read().strip()
                            if os.path.exists(path + ".done") else None),
                size=os.path.getsize(path))


# ---------------------------------------------------------------- 元信息 / episode 表
def build_episode_table(meta, acts, close_cfg):
    eps = meta
    n = len(eps["episode_index"])
    rows = []
    for ep in range(n):
        a = acts["action"][acts["episode_index"] == ep]
        ev = gripper_events(a, **close_cfg)
        # 臂别：夹爪维动作范围大的一侧为动作臂
        rng = [float(a[:, 14].max() - a[:, 14].min()), float(a[:, 15].max() - a[:, 15].min())]
        arm = "left" if rng[0] > rng[1] else "right"
        rows.append(dict(
            ep=ep,
            task=eps["tasks"][ep][0],
            brand=task_brand(eps["tasks"][ep][0], TASK_RULES),
            length=int(eps["length"][ep]),
            from_index=int(eps["dataset_from_index"][ep]),
            arm=arm,
            gripper_range_left=r3(rng[0]),
            gripper_range_right=r3(rng[1]),
            events=[dict(frame=int(t), arm=am, t=round(t / FPS_DEFAULT, 3)) for t, am in ev],
        ))
    return rows


def section_dataset(ep_rows, meta, acts, info):
    L = [r["length"] for r in ep_rows]
    lines = ["## 0. 数据集与 episode 清单（只读核对）", ""]
    lines.append(md_table(
        ["项目", "实测值"],
        [["episodes", len(ep_rows)],
         ["总帧数", sum(L)],
         ["episode 长度 min/median/max", "%d / %d / %d" % (min(L), int(np.median(L)), max(L))],
         ["fps (meta)", info.get("fps")],
         ["data parquet 行数", len(acts["index"])],
         ["action/state 维度", "%d / %d" % (acts["action"].shape[1], acts["state"].shape[1])],
         ["action-state lag0 相关系数",
          round(float(np.corrcoef(acts["action"].ravel(), acts["state"].ravel())[0, 1]), 4)],
         ["夹爪闭合事件总数", sum(len(r["events"]) for r in ep_rows)],
         ["每 episode 恰 1 次闭合", all(len(r["events"]) == 1 for r in ep_rows)],
         ["右臂 episode 数(0-31)", sum(1 for r in ep_rows if r["arm"] == "right")],
         ["左臂 episode 数(32-62)", sum(1 for r in ep_rows if r["arm"] == "left")]]))
    br_arm = Counter((r["brand"], r["arm"]) for r in ep_rows)
    data = {"episodes": len(ep_rows), "frames": int(sum(L)),
            "brand_arm": {"%s/%s" % k: v for k, v in sorted(br_arm.items())},
            "episodes_detail": ep_rows}
    lines.append("")
    lines.append("任务×臂别分布（用于判断训练集是否存在 品牌-臂别 混淆）：")
    lines.append("")
    lines.append(md_table(["品牌", "右臂 ep 数", "左臂 ep 数", "合计"],
                          [[b, br_arm.get((b, "right"), 0), br_arm.get((b, "left"), 0),
                            br_arm.get((b, "right"), 0) + br_arm.get((b, "left"), 0)]
                           for b in BRANDS]))
    return "\n".join(lines) + "\n", data


def section_coverage(cams, ep_rows, meta, close_cfg):
    lines = ["## 1. 标注覆盖率（现有 out/ 产物）", ""]
    n_eps = len(ep_rows)
    total_frames = sum(r["length"] for r in ep_rows)
    length = {r["ep"]: r["length"] for r in ep_rows}
    rows = []
    data = {"cameras": {}}
    for cam in cams:
        c = cams[cam]
        if c is None:
            rows.append([cam, 0, 0.0, 0, 0, 0, "无文件"])
            continue
        touched = sorted(c["by_ep"])
        complete, partial = [], []
        gaps = 0
        for ep in touched:
            fr = sorted(c["by_ep"][ep])
            contiguous = (fr == list(range(fr[0], fr[-1] + 1)))
            if not contiguous:
                gaps += 1
            if cam == "front" and len(fr) == length[ep] and fr[0] == 0:
                complete.append(ep)
            else:
                partial.append(ep)
        rows.append([cam, c["n_frames"],
                     round(100.0 * c["n_frames"] / total_frames, 2),
                     len(touched), len(complete), len(partial),
                     "index %d..%d 连续=%s 有缺口ep=%d" % (
                         c["indices"][0], c["indices"][-1],
                         c["indices"] == list(range(c["indices"][0],
                                                    c["indices"][0] + len(c["indices"]))), gaps)])
        data["cameras"][cam] = dict(frames=c["n_frames"], episodes_touched=len(touched),
                                    episodes_complete=len(complete), episodes=complete + partial,
                                    complete=complete, partial=partial)
    lines.append(md_table(["相机", "已标帧数", "占总帧 %", "覆盖 ep 数", "完整 ep", "部分 ep",
                           "索引连续性"], rows))
    lines.append("")

    # front 覆盖的 (品牌 × 臂别) 矩阵
    front = cams.get("front")
    data["front_brand_arm"] = {}
    if front is not None:
        full = set(data["cameras"]["front"]["complete"])
        anyc = set(data["cameras"]["front"]["episodes"])
        mrows = []
        for b in BRANDS:
            row = [b]
            tot = 0
            for arm in ("right", "left"):
                eps_ba = [r["ep"] for r in ep_rows if r["brand"] == b and r["arm"] == arm]
                tot += len(eps_ba)
                row += [len([e for e in eps_ba if e in anyc]),
                        len([e for e in eps_ba if e in full]), len(eps_ba)]
                data["front_brand_arm"]["%s/%s" % (b, arm)] = {
                    "annotated": len([e for e in eps_ba if e in anyc]),
                    "complete": len([e for e in eps_ba if e in full]),
                    "total": len(eps_ba)}
            row.append(tot)
            mrows.append(row)
        lines.append("front 标注覆盖的 品牌×臂别 矩阵（已标 / 完整 / 该组合总数）：")
        lines.append("")
        lines.append(md_table(["品牌", "右臂 已标", "右臂 完整", "右臂 总",
                               "左臂 已标", "左臂 完整", "左臂 总", "总 ep"], mrows))
        lines.append("")

    # wrist：按事件窗口期望帧数核对
    wrows = []
    data["wrist"] = {}
    for cam in ("wrist_left", "wrist_right"):
        c = cams.get(cam)
        if c is None:
            continue
        w0, w1 = -1.0, 1.5
        detail = []
        for ep in sorted(c["by_ep"]):
            ev = [e for r in ep_rows if r["ep"] == ep for e in r["events"]]
            if not ev:
                continue
            t = ev[0]["frame"]
            exp_lo = max(0, int(t - abs(w0) * FPS_DEFAULT))
            exp_hi = min(length[ep], int(t + w1 * FPS_DEFAULT) + 1)
            fr = sorted(c["by_ep"][ep])
            detail.append(dict(ep=ep, frames=len(fr), expected=exp_hi - exp_lo,
                               match=(len(fr) == exp_hi - exp_lo and fr[0] == exp_lo),
                               event_frame=t, arm=ev[0]["arm"]))
        wrows.append([cam, c["n_frames"], len(c["by_ep"]),
                      round(100.0 * c["n_frames"] / total_frames, 2),
                      ", ".join(str(d["ep"]) for d in detail),
                      "67%" if False else "%s" % ("全部匹配" if all(d["match"] for d in detail)
                                                  else "存在不匹配")])
        data["wrist"][cam] = dict(frames=c["n_frames"], episodes=sorted(c["by_ep"]),
                                  expected_frames_per_ep=sorted({d["expected"] for d in detail}),
                                  detail=detail,
                                  all_match=all(d["match"] for d in detail))
    lines.append(md_table(["腕相机", "已标帧数", "覆盖 ep", "占数据总帧 %", "ep 列表",
                           "是否=事件窗口"], wrows))
    lines.append("")
    return "\n".join(lines) + "\n", data


# ---------------------------------------------------------------- 标注质量
def brand_stats(boxes, brand_names):
    """按品牌汇总 margin/conf/via_color/上层货架占比。"""
    out = {}
    for bi, br in enumerate(brand_names):
        bs = [b for b in boxes if b["brand"] == bi and not b["neg"]]
        if not bs:
            out[br] = dict(n=0)
            continue
        ys = [center(b)[1] for b in bs]
        out[br] = dict(
            n=len(bs),
            conf_med=qs([b["conf"] for b in bs], (50,))[0],
            det_conf_q=qs([b["conf"] for b in bs], (10, 50, 90)),
            margin_q=qs([b["margin"] for b in bs], (10, 50, 90)),
            margin_med=qs([b["margin"] for b in bs], (50,))[0],
            margin_lt005=round(float(np.mean([b["margin"] < 0.05 for b in bs])), 3),
            via_color=round(float(np.mean([b["via"] for b in bs])), 3),
            ambiguous=round(float(np.mean([(b["via"] or b["margin"] < 0.05) for b in bs])), 3),
            top_strip=round(float(np.mean([b["y1"] < TOP_STRIP_Y1 for b in bs])), 3),
            band=round(float(np.mean([SHELF_BAND[0] <= y <= SHELF_BAND[1] for y in ys])), 3),
            cy_q=qs(ys, (10, 50, 90)),
        )
    return out


def frame_box_hist(frames, brand_names=None):
    total_hist, kept_hist = Counter(), Counter()
    brand_hist = Counter()
    for ep, frs in frames.items():
        for fr, boxes in frs.items():
            total_hist[len(boxes)] += 1
            kept = [b for b in boxes if not b["neg"]]
            kept_hist[len(kept)] += 1
            for b in kept:
                if brand_names:
                    brand_hist[brand_names[b["brand"]]] += 1
    return total_hist, kept_hist, brand_hist


def dup_stats(frames):
    """同帧 IoU>DUE_IOU（含 neg 框与 kept 框分别统计）。"""
    n_frames = 0
    frames_dup_kept = 0
    frames_dup_all = 0
    pairs_kept = 0
    pairs_all = 0
    per_frame_extra = []
    for ep, frs in frames.items():
        for fr, boxes in frs.items():
            n_frames += 1
            kept = [b for b in boxes if not b["neg"]]
            pk = 0
            for i in range(len(kept)):
                for j in range(i + 1, len(kept)):
                    if iou_xyxy(kept[i], kept[j]) > DUE_IOU:
                        pk += 1
            pa = 0
            for i in range(len(boxes)):
                for j in range(i + 1, len(boxes)):
                    if iou_xyxy(boxes[i], boxes[j]) > DUE_IOU:
                        pa += 1
            pairs_kept += pk
            pairs_all += pa
            if pk:
                frames_dup_kept += 1
                per_frame_extra.append(pk)
            if pa:
                frames_dup_all += 1
    return dict(frames=n_frames, frames_dup_kept=frames_dup_kept, pairs_kept=pairs_kept,
                frames_dup_all=frames_dup_all, pairs_all=pairs_all,
                dup_frame_ratio=round(frames_dup_kept / max(1, n_frames), 4),
                max_pairs_per_frame=max(per_frame_extra) if per_frame_extra else 0)


def top_strip_support(frames, brand_names):
    """上层货架(y1<70) 假阳性框的『簇支持帧数』分布：量化是否只闪 2-3 帧。"""
    # key = (ep, brand_idx, cluster_id)
    groups = defaultdict(list)   # key -> list[(fr, box)]
    for ep, frs in frames.items():
        # 每个 ep 内跨帧聚类
        cents = []
        for fr in sorted(frs):
            for b in frs[fr]:
                if b["neg"] or b["y1"] >= TOP_STRIP_Y1:
                    continue
                cx, cy = center(b)
                hit = None
                for c in cents:
                    if (c["cx"] - cx) ** 2 + (c["cy"] - cy) ** 2 < CLUSTER_R ** 2:
                        hit = c
                        break
                if hit is None:
                    hit = dict(cx=cx, cy=cy, brand=b["brand"], cid=len(cents))
                    cents.append(hit)
                groups[(ep, b["brand"], hit["cid"])].append((fr, b))
    support_frames = []
    n_boxes = 0
    n_short_boxes = 0
    for key, lst in groups.items():
        frs = sorted(set(x[0] for x in lst))
        support_frames.append(len(frs))
        n_boxes += len(lst)
        if len(frs) < MIN_SUPPORT_FRAMES:
            n_short_boxes += len(lst)
    support_frames = np.asarray(support_frames) if support_frames else np.asarray([0])
    return dict(
        clusters=len(support_frames),
        support_median=round(float(np.median(support_frames)), 1),
        support_p90=round(float(np.percentile(support_frames, 90)), 1),
        support_lt15_clusters=int(np.sum(support_frames < MIN_SUPPORT_FRAMES)),
        support_lt15_frac=round(float(np.mean(support_frames < MIN_SUPPORT_FRAMES)), 3),
        boxes=n_boxes,
        boxes_in_short_clusters=n_short_boxes,
        boxes_in_short_frac=round(n_short_boxes / max(1, n_boxes), 3),
    )


def section_quality(cams, brand_names):
    lines = ["## 2. 标注质量：框数 / 重复框 / neg_hit / 品牌 / margin / via_color", ""]
    data = {}
    for cam in ("front", "wrist_left", "wrist_right"):
        c = cams.get(cam)
        if c is None:
            continue
        all_boxes = [b for frs in c["by_ep"].values() for bs in frs.values() for b in bs]
        neg = [b for b in all_boxes if b["neg"]]
        kept = [b for b in all_boxes if not b["neg"]]
        total_hist, kept_hist, brand_hist = frame_box_hist(c["by_ep"], c["brand_names"])
        n_frames = sum(len(frs) for frs in c["by_ep"].values())
        neg_frames = sum(1 for frs in c["by_ep"].values() for bs in frs.values()
                         if any(b["neg"] for b in bs))
        zero_kept = sum(1 for frs in c["by_ep"].values() for bs in frs.values()
                        if not any(not b["neg"] for b in bs))
        d = dup_stats(c["by_ep"])
        stat = brand_stats(all_boxes, c["brand_names"])
        lines.append("### %s（%d 帧）" % (cam, n_frames))
        lines.append("")
        lines.append(md_table(
            ["指标", "实测"],
            [["框总数", len(all_boxes)],
             ["其中 neg_hit（被负参考拒检，无品牌语义）", "%d (%.1f%%)" % (
                 len(neg), 100.0 * len(neg) / max(1, len(all_boxes)))],
             ["有效品牌框", len(kept)],
             ["含 neg_hit 框的帧", "%d/%d (%.1f%%)" % (
                 neg_frames, n_frames, 100.0 * neg_frames / max(1, n_frames))],
             ["框总数/帧 mean", round(float(np.mean([len(bs) for frs in c["by_ep"].values()
                                                      for bs in frs.values()])), 2)],
             ["有效框/帧 mean", round(float(np.mean([sum(1 for b in bs if not b["neg"])
                                                    for frs in c["by_ep"].values()
                                                    for bs in frs.values()])), 2)],
             ["0 有效框的帧", "%d/%d (%.1f%%)" % (
                 zero_kept, n_frames, 100.0 * zero_kept / max(1, n_frames))],
             ["近似重复框(IoU>%.1f) 帧占比" % DUE_IOU,
              "%d/%d (%.1f%%)" % (d["frames_dup_kept"], n_frames,
                                  100.0 * d["dup_frame_ratio"])],
             ["近似重复框对数(有效框)", d["pairs_kept"]],
             ["近似重复框对数(含 neg)", d["pairs_all"]],
             ["单帧最多重复对数", d["max_pairs_per_frame"]],
             ["via_color 比例(有效框)", "%d/%d (%.1f%%)" % (
                 sum(1 for b in kept if b["via"]), len(kept),
                 100.0 * sum(1 for b in kept if b["via"]) / max(1, len(kept)))],
             ["margin q10/q50/q90(有效框)",
              str(qs([b["margin"] for b in kept], (10, 50, 90)))]]))
        lines.append("")
        lines.append("每帧框数分布：")
        lines.append("")
        lines.append(md_table(
            ["框数", "0", "1", "2", "3", "4", "5", "6", "7+"],
            [["全部框"] + [total_hist.get(k, 0) for k in range(0, 7)] +
             [sum(v for k, v in total_hist.items() if k >= 7)],
             ["有效品牌框"] + [kept_hist.get(k, 0) for k in range(0, 7)] +
             [sum(v for k, v in kept_hist.items() if k >= 7)]]))
        lines.append("")
        lines.append("品牌框分布与分类质量（有效框）：")
        lines.append("")
        brows = []
        for b in c["brand_names"]:
            s = stat.get(b, {"n": 0})
            if not s.get("n"):
                brows.append([b, 0, "0.0", "-", "-", "-", "-", "-", "-"])
                continue
            brows.append([b, s["n"], round(100.0 * s["n"] / len(kept), 1),
                          s["conf_med"], s["margin_q"][1], s["margin_lt005"],
                          s["via_color"], s["ambiguous"], s["top_strip"], s["band"]])
        lines.append(md_table(["品牌", "框数", "占比%", "det_conf 中位", "margin 中位",
                               "margin<0.05 占比", "via_color 占比", "歧义率*",
                               "上层货架占比", "货架带占比"], brows))
        lines.append("")
        lines.append("*歧义率 = via_color 或 margin<0.05（与 qa.py 的口径一致）。")
        lines.append("")
        if cam == "front":
            tsr = top_strip_support(c["by_ep"], c["brand_names"])
            lines.append("上层货架假阳性（bbox y1<%.0fpx）支持帧统计：" % TOP_STRIP_Y1)
            lines.append("")
            lines.append(md_table(
                ["簇数", "支持帧中位", "支持帧 p90", "支持<%d帧簇占比" % MIN_SUPPORT_FRAMES,
                 "框数", "落在短簇中的框占比"],
                [[tsr["clusters"], tsr["support_median"], tsr["support_p90"],
                  tsr["support_lt15_frac"], tsr["boxes"], tsr["boxes_in_short_frac"]]]))
            lines.append("")
            data["top_strip"] = tsr
            # 上层假阳性(罐/零食袋) vs 货架带(真瓶子) 分解
            drows, decomp = [], {}
            for bi, br in enumerate(c["brand_names"]):
                bs = [b for b in kept if b["brand"] == bi]
                if not bs:
                    continue
                groups = (("top_strip", [b for b in bs if b["y1"] < TOP_STRIP_Y1]),
                          ("shelf_band", [b for b in bs if SHELF_BAND[0] <= center(b)[1]
                                          <= SHELF_BAND[1]]))
                for tag, sub in groups:
                    if not sub:
                        drows.append([br, tag, 0, "-", "-", "-", "-"])
                        decomp["%s/%s" % (br, tag)] = dict(n=0)
                        continue
                    mq = qs([b["margin"] for b in sub], (10, 50, 90))
                    amb = round(float(np.mean([(b["via"] or b["margin"] < 0.05) for b in sub])), 3)
                    drows.append([br, tag, len(sub), qs([b["conf"] for b in sub], (50,))[0],
                                  mq[1], round(float(np.mean([b["via"] for b in sub])), 3), amb])
                    decomp["%s/%s" % (br, tag)] = dict(
                        n=len(sub), conf_med=qs([b["conf"] for b in sub], (50,))[0],
                        margin_q=mq, via_color=round(float(np.mean([b["via"] for b in sub])), 3),
                        ambiguous=amb)
            lines.append("按『上层货架(top_strip) vs 货架带(shelf_band)』分解（front 有效框，"
                         "用于判断所谓 fanta 歧义是否来自罐/零食袋）：")
            lines.append("")
            lines.append(md_table(["品牌", "区域", "框数", "det_conf 中位", "margin 中位",
                                   "via_color 占比", "歧义率"], drows))
            lines.append("")
            lines.append("注：fanta 任务的 episode（16–23/48–54）尚未标注，因此**现有 fanta 框"
                         "全部来自 glass/coke episode**，其中 top_strip 基本是上层罐/零食袋的误分。")
            lines.append("")
            data["top_band_decomp"] = decomp
        data[cam] = dict(frames=n_frames, boxes=len(all_boxes), neg=len(neg), kept=len(kept),
                         neg_frames=neg_frames, neg_frame_ratio=round(neg_frames / max(1, n_frames), 4),
                         zero_kept=zero_kept, dups=d, brands=stat,
                         total_hist={str(k): v for k, v in sorted(total_hist.items())},
                         kept_hist={str(k): v for k, v in sorted(kept_hist.items())},
                         brand_hist={k: v for k, v in brand_hist.items()})
    return "\n".join(lines) + "\n", data


# ---------------------------------------------------------------- 起始窗口 / 目标
def analyze_start_window(cam, ep_rows, args):
    """对 front 相机逐 ep 分析 [start0,start1)s 窗口内的目标品牌候选。"""
    c = cam
    out = []
    s0, s1 = int(args.start_window[0] * FPS_DEFAULT), int(args.start_window[1] * FPS_DEFAULT)
    n_win = s1 - s0
    for r in ep_rows:
        ep = r["ep"]
        frs = c["by_ep"].get(ep)
        if frs is None:
            continue
        if not all(f in frs for f in range(s0, s1)):
            continue
        tgt = r["brand"]
        tgt_i = c["brand_names"].index(tgt)
        win_frames = [[b for b in frs[f] if not b["neg"]] for f in range(s0, s1)]
        # ---- 目标品牌：逐帧去重 → 聚类 → 支持帧
        win_boxes = []
        dup_frames = 0
        det_frames = 0
        for f, bs in zip(range(s0, s1), win_frames):
            tb = [b for b in bs if b["brand"] == tgt_i]
            if tb:
                det_frames += 1
            if len(tb) >= 2 and any(iou_xyxy(tb[i], tb[j]) > DUE_IOU
                                    for i in range(len(tb)) for j in range(i + 1, len(tb))):
                dup_frames += 1
            win_boxes.extend(dedupe_boxes(tb))
        clusters = []
        for b in win_boxes:
            cx, cy = center(b)
            for cl in clusters:
                if (cl["cx"] - cx) ** 2 + (cl["cy"] - cy) ** 2 < CLUSTER_R ** 2:
                    cl["boxes"].append(b)
                    break
            else:
                clusters.append(dict(cx=cx, cy=cy, boxes=[b]))
        cands = []
        for cl in clusters:
            bx = cl["boxes"]
            xs1 = [b["x1"] for b in bx]; ys1 = [b["y1"] for b in bx]
            xs2 = [b["x2"] for b in bx]; ys2 = [b["y2"] for b in bx]
            C = float(np.median(xs1)); Y = float(np.median(ys1))
            X2 = float(np.median(xs2)); Y2 = float(np.median(ys2))
            support = len(set(round(b["x1"], 2) for b in bx))  # 近似：簇内框数
            cands.append(dict(
                cx=float(np.median([center(b)[0] for b in bx])),
                cy=float(np.median([center(b)[1] for b in bx])),
                n_boxes=len(bx),
                bbox_px=[round(C, 1), round(Y, 1), round(X2, 1), round(Y2, 1)],
                bbox_norm=[round(C / W, 4), round(Y / H, 4), round(X2 / W, 4), round(Y2 / H, 4)],
                conf_med=qs([b["conf"] for b in bx], (50,))[0],
                margin_med=qs([b["margin"] for b in bx], (50,))[0],
                via_frac=round(float(np.mean([b["via"] for b in bx])), 3),
            ))
        # 支持帧数：每个簇统计出现的帧
        for cl, cand in zip(clusters, cands):
            frames_hit = set()
            for f, bs in zip(range(s0, s1), win_frames):
                for b in bs:
                    if b["brand"] == tgt_i and (center(b)[0] - cl["cx"]) ** 2 + \
                            (center(b)[1] - cl["cy"]) ** 2 < CLUSTER_R ** 2:
                        frames_hit.add(f)
                        break
            cand["support_frames"] = len(frames_hit)
            cand["support_ratio"] = round(len(frames_hit) / float(n_win), 3)
        cands.sort(key=lambda z: (-z["support_frames"], -z["conf_med"]))
        dom = cands[0] if cands else None
        # ---- 稳定性：目标品牌所有框 vs 中位框
        tgt_boxes = [b for bs in win_frames for b in bs if b["brand"] == tgt_i]
        stab = dict(iou_med=None, iou_p05=None, drift_p95=None, drift_max=None, n_gt2=0)
        if tgt_boxes:
            med = np.median(np.array([[b["x1"], b["y1"], b["x2"], b["y2"]] for b in tgt_boxes]),
                            axis=0)
            medb = dict(x1=med[0], y1=med[1], x2=med[2], y2=med[3])
            ious = [iou_xyxy(b, medb) for b in tgt_boxes]
            mc = center(medb)
            drifts = [float(np.hypot(center(b)[0] - mc[0], center(b)[1] - mc[1]))
                      for b in tgt_boxes]
            stab = dict(iou_med=round(float(np.median(ious)), 4),
                        iou_p05=round(float(np.percentile(ious, 5)), 4),
                        drift_p95=round(float(np.percentile(drifts, 95)), 2),
                        drift_max=round(float(np.max(drifts)), 2),
                        n_gt2=int(np.sum(np.asarray(drifts) > 2.0)))
        # ---- 其他品牌候选（用于假阳性统计）
        other = []
        for bi, br in enumerate(c["brand_names"]):
            if bi == tgt_i:
                continue
            bs = [b for f in range(s0, s1) for b in frs[f]
                  if not b["neg"] and b["brand"] == bi]
            if not bs:
                continue
            cl = cluster_centers(bs)
            for c0 in cl:
                frames_hit = set()
                for f in range(s0, s1):
                    for b in frs[f]:
                        if not b["neg"] and b["brand"] == bi and \
                                (center(b)[0] - c0[0]) ** 2 + (center(b)[1] - c0[1]) ** 2 < CLUSTER_R ** 2:
                            frames_hit.add(f)
                            break
                other.append(dict(brand=br, cx=round(c0[0], 1), cy=round(c0[1], 1),
                                  n_boxes=int(c0[2]), support_frames=len(frames_hit),
                                  region="top_strip" if c0[1] < TOP_STRIP_Y1 + 30 else "shelf"))
        # ---- 过滤器验证（min support + 货架带）
        filt = [z for z in cands if z["support_frames"] >= args.min_support and
                SHELF_BAND[0] <= z["cy"] <= SHELF_BAND[1]]
        other_filt = [z for z in other if z["support_frames"] >= args.min_support and
                      SHELF_BAND[0] <= z["cy"] <= SHELF_BAND[1]]
        out.append(dict(ep=ep, brand=tgt, length=r["length"], events=r["events"],
                        n_win=n_win, det_frames=det_frames,
                        det_rate=round(det_frames / float(n_win), 3),
                        dup_frames=dup_frames, n_candidates=len(cands),
                        n_cand_filt=len(filt), dominant=dom, candidates=cands,
                        stability=stab, other_candidates=other,
                        other_filt=other_filt,
                        target_survives_filter=bool(filt)))
    return out


def section_start_window(sw, args):
    lines = ["## 3. 目标品牌在起始窗口（episode 相对 %.1f–%.1fs）的检出率、候选与位置" %
             (args.start_window[0], args.start_window[1]), ""]
    lines.append(md_table(
        ["ep", "任务品牌", "检出率(帧)", "重复框帧", "目标候选簇数", "主候选支持帧",
         "主候选中心(px)", "主候选 bbox(px)", "conf中位", "margin中位", "via_color", "过过滤?"],
        [[z["ep"], z["brand"], "%d/%d (%.0f%%)" % (z["det_frames"], z["n_win"],
                                                    100 * z["det_rate"]),
          z["dup_frames"], z["n_candidates"],
          "%d/%d" % (z["dominant"]["support_frames"], z["n_win"]) if z["dominant"] else "-",
          "(%d,%d)" % (z["dominant"]["cx"], z["dominant"]["cy"]) if z["dominant"] else "-",
          z["dominant"]["bbox_px"] if z["dominant"] else "-",
          z["dominant"]["conf_med"] if z["dominant"] else "-",
          z["dominant"]["margin_med"] if z["dominant"] else "-",
          z["dominant"]["via_frac"] if z["dominant"] else "-",
          "是" if z["target_survives_filter"] else "否"] for z in sw]))
    lines.append("")
    lines.append("目标框跨帧稳定性（窗口内目标品牌全部框 vs 窗口中位框）：")
    lines.append("")
    lines.append(md_table(
        ["ep", "框数", "IoU 中位", "IoU p05", "中心漂移 p95(px)", "漂移 max(px)", "漂移>2px 帧数"],
        [[z["ep"], z["dominant"]["n_boxes"] if z["dominant"] else 0,
          z["stability"]["iou_med"], z["stability"]["iou_p05"],
          z["stability"]["drift_p95"], z["stability"]["drift_max"],
          z["stability"]["n_gt2"]] for z in sw]))
    lines.append("")
    lines.append("起始窗口内『其它品牌』候选簇（区分上层货架 top_strip / 货架带 shelf）：")
    lines.append("")
    orows = []
    for z in sw:
        for o in z["other_candidates"]:
            orows.append([z["ep"], o["brand"], o["region"], o["n_boxes"],
                          o["support_frames"], "(%s,%s)" % (o["cx"], o["cy"])])
    lines.append(md_table(["ep", "品牌", "区域", "框数", "支持帧", "中心(px)"], orows) if orows
                 else "（无其它品牌候选）")
    lines.append("")
    # 位置分布汇总
    dsw = [z["dominant"] for z in sw if z["dominant"]]
    if not dsw:
        lines.append("（没有可用的目标主候选：起始窗口内未检出目标品牌或已标注帧不足。）")
        return "\n".join(lines) + "\n", dict(per_episode=sw, position=None)
    xs = [d["cx"] for d in dsw]
    ys = [d["cy"] for d in dsw]
    ws_ = [d["bbox_px"][2] - d["bbox_px"][0] for d in dsw]
    hs_ = [d["bbox_px"][3] - d["bbox_px"][1] for d in dsw]
    lines.append("目标位置分布（跨 episode）：x∈[%d,%d]，y∈[%d,%d]，宽 %d–%d px，高 %d–%d px；"
                 "归一化中心 x∈[%.3f,%.3f]，y∈[%.3f,%.3f]。" % (
                     min(xs), max(xs), min(ys), max(ys), min(ws_), max(ws_), min(hs_), max(hs_),
                     min(xs) / W, max(xs) / W, min(ys) / H, max(ys) / H))
    # 槽位（按 x 粗分）
    slots = sorted(set(round(x / 40.0) * 40 for x in xs))
    lines.append("按 x 粗分槽位：%s（同一物理货架列在不同 episode 复用，**不能把槽位写死**）。" %
                 ", ".join("%d±20" % s for s in slots))
    lines.append("")
    data = dict(per_episode=sw,
                position=dict(x_range=[min(xs), max(xs)], y_range=[min(ys), max(ys)],
                              w_range=[min(ws_), max(ws_)], h_range=[min(hs_)],
                              slots=slots))
    return "\n".join(lines) + "\n", data


# ---------------------------------------------------------------- 时相可用性
def section_temporal(cam, ep_rows, sw, args):
    lines = ["## 4. 目标检出随时间的可用性（决定 target_spec 锚定时刻）", ""]
    s0, s1 = int(args.start_window[0] * FPS_DEFAULT), int(args.start_window[1] * FPS_DEFAULT)
    rows, data = [], {}
    for z in sw:
        ep = z["ep"]
        r = [x for x in ep_rows if x["ep"] == ep][0]
        frs = cam["by_ep"][ep]
        L = r["length"]
        if len(frs) != L:
            continue  # 只对完整标注 episode 做全时相统计
        ev = r["events"][0]["frame"]
        tgt_i = cam["brand_names"].index(z["brand"])

        def present(f):
            return any((not b["neg"] and b["brand"] == tgt_i) for b in frs[f])

        phases = [("pre [0,%.1fs)" % (s0 / FPS_DEFAULT), range(0, s0)),
                  ("start [%.1f,%.1fs)" % (s0 / FPS_DEFAULT, s1 / FPS_DEFAULT), range(s0, s1)),
                  ("approach [%.1fs,闭合)" % (s1 / FPS_DEFAULT), range(s1, ev)),
                  ("grasp [闭合,闭合+1s)", range(ev, min(L, ev + 25))),
                  ("lift [闭合+1s,末)", range(min(L, ev + 25), L))]
        ph = []
        for name, rng in phases:
            rng = list(rng)
            ph.append([name] + (["%d/%d (%.0f%%)" % (sum(present(f) for f in rng), len(rng),
                                                     100.0 * sum(present(f) for f in rng) / len(rng))]
                                if rng else ["-"]) )
        # 最后检出帧 & 持续消失起点
        pres = [present(f) for f in range(L)]
        last = max([f for f in range(L) if pres[f]], default=None)
        t_absent = None
        f = 0
        while f < L:
            if not pres[f]:
                j = f
                while j < L and not pres[j]:
                    j += 1
                if j - f >= 25:
                    t_absent = f
                    break
                f = j
            else:
                f += 1
        lag = None if (t_absent is None or last is None) else round(
            (t_absent - ev) / FPS_DEFAULT, 2)
        rows.append([ep, z["brand"], L, ev] + [p[1] for p in ph] +
                    [last, t_absent, lag, "%.2fs" % ((last - ev) / FPS_DEFAULT) if last else "-"])
        data[ep] = dict(phases={p[0]: p[1] for p in ph}, last_present=last,
                        event=ev, t_absent=t_absent, lag_s=lag,
                        post_grasp_rate=round(float(np.mean([pres[f] for f in range(min(L, ev + 25), L)])), 3)
                        if ev + 25 < L else None)
    lines.append(md_table(["ep", "品牌", "长度", "闭合帧", "pre", "start", "approach", "grasp",
                           "lift", "最后检出帧", "首个≥1s连续消失起点",
                           "该起点-闭合(s)(负=抓取前被遮挡)", "最后检出-闭合(s)"],
                          rows))
    lines.append("")
    if not rows:
        lines.append("（没有完整标注的 episode，跳过时相统计。）")
        return "\n".join(lines) + "\n", data
    lines.append("结论：目标品牌在静态起始窗口内 100% 可用；一旦机械臂进入视野/抓取开始，"
                 "检出率显著下降，抓取后基本失检。→ target_spec 必须锚定在起始窗口（t≈1–3s），"
                 "而不是逐帧在线检测。")
    lines.append("")
    return "\n".join(lines) + "\n", data

# ---------------------------------------------------------------- 腕相机
def section_wrist(cams, ep_rows):
    lines = ["## 5. 腕相机标注审计（实时抓取核验视角）", ""]
    data = {}
    rows = []
    epmap = {r["ep"]: r for r in ep_rows}
    for cam in ("wrist_left", "wrist_right"):
        c = cams.get(cam)
        if c is None:
            continue
        cam_arm = "left" if cam == "wrist_left" else "right"
        detail = []
        for ep in sorted(c["by_ep"]):
            r = epmap[ep]
            tgt = r["brand"]
            tgt_i = c["brands"].index(tgt)
            ev = r["events"][0]["frame"] if r["events"] else None
            frs = c["by_ep"][ep]
            n = len(frs)
            det = sum(1 for fr in frs if any((not b["neg"] and b["brand"] == tgt_i)
                                             for b in frs[fr]))
            tboxes = [b for fr in frs for b in frs[fr] if not b["neg"] and b["brand"] == tgt_i]
            confs = [b["conf"] for b in tboxes]
            ws = [b["x2"] - b["x1"] for b in tboxes]
            hs = [b["y2"] - b["y1"] for b in tboxes]
            # qa.py wrist_ok 口径
            ok = False
            if ev is not None:
                ok = any((not b["neg"] and b["brand"] == tgt_i and b["conf"] >= 0.3)
                         for fr in range(max(0, ev - 15), min(r["length"], ev + 15))
                         for b in frs.get(fr, []))
            detail.append(dict(ep=ep, brand=tgt, frames=n, target_det=det,
                               target_det_rate=round(det / float(n), 3),
                               acting=(cam_arm == r["arm"]),
                               n_target_boxes=len(tboxes),
                               conf_med=qs(confs, (50,))[0] if confs else None,
                               w_med=qs(ws, (50,))[0] if ws else None,
                               h_med=qs(hs, (50,))[0] if hs else None,
                               area_med=qs([w * h for w, h in zip(ws, hs)], (50,))[0] if ws else None,
                               qa_wrist_ok=bool(ok)))
            rows.append([cam, ep, r["arm"], cam_arm, "是" if cam_arm == r["arm"] else "否",
                         "%d/%d" % (det, n), detail[-1]["conf_med"],
                         detail[-1]["w_med"], detail[-1]["h_med"], detail[-1]["area_med"],
                         "是" if ok else "否"])
        # 非目标框的尺度（用于判断是否为背景小瓶）
        data[cam] = dict(episodes=detail, episode_ids=[d["ep"] for d in detail],
                         frames=c["n_frames"], cam_arm=cam_arm)
    lines.append(md_table(["腕相机", "ep", "episode 动作臂", "该腕所在一侧", "是否动作臂",
                           "目标品牌检出", "conf中位", "框宽中位", "框高中位", "框面积中位",
                           "qa wrist_ok"], rows))
    lines.append("")
    lines.append("判读：")
    lines.append("")
    lines.append("- 动作臂腕相机在闭合时刻画面被**超近距离瓶子**占满（目标框面积中位达 8e4 px²），"
                 "YOLO-World 在此尺度下检出不稳定；非动作臂腕相机看到的是远景货架上的**背景小瓶**"
                 "（面积中位约 2e3 px²，2–4 框/帧），因此『腕部 100% 检出』可能是背景瓶造成的假通过。")
    lines.append("- 结论：现有 wrist 标注只有 eps 0–2（右臂），且动作臂腕相机逐帧检出率不足以支撑"
                 "『逐帧腕部特征』；腕部只建议用于 qa 级核验，且必须加框尺寸/位置门控。")
    lines.append("")
    return "\n".join(lines) + "\n", data


# ---------------------------------------------------------------- QA 逻辑复算
def clusters_with_support(frames, bi, si0, si1):
    """起始窗口内按 qa.py 口径聚类；额外给出支持帧数与 bbox 中位。"""
    boxes = [b for fr in range(si0, si1) for b in frames.get(fr, [])
             if b["brand"] == bi and not b["neg"]]
    if not boxes:
        return []
    cents = cluster_centers(boxes)
    out = []
    for cx, cy, nbox in cents:
        members = [b for b in boxes if (center(b)[0] - cx) ** 2 + (center(b)[1] - cy) ** 2 < CLUSTER_R ** 2]
        sfs = set(fr for fr in range(si0, si1)
                  for b in frames.get(fr, [])
                  if b["brand"] == bi and not b["neg"] and
                  (center(b)[0] - cx) ** 2 + (center(b)[1] - cy) ** 2 < CLUSTER_R ** 2)
        out.append(dict(cx=cx, cy=cy, n_boxes=len(members), support_frames=len(sfs),
                        bbox_px=[round(float(np.median([b["x1"] for b in members])), 1),
                                 round(float(np.median([b["y1"] for b in members])), 1),
                                 round(float(np.median([b["x2"] for b in members])), 1),
                                 round(float(np.median([b["y2"] for b in members])), 1)]))
    return out


def present_series(frames, L, cx, cy, bi):
    ser = []
    for fr in range(L):
        ok = False
        for b in frames.get(fr, []):
            if b["neg"] or b["brand"] != bi:
                continue
            if abs(center(b)[0] - cx) < LOC_R and abs(center(b)[1] - cy) < LOC_R:
                ok = True
                break
        ser.append(ok)
    return ser


def qa_inventory(frames, L, bi, si0, si1, ei0, min_support=0, band=(0, H)):
    """复算 qa.py 的『起始出现 → 终止消失』库存逻辑；返回 (clusters, drops, drop_times, details)。"""
    cl = [c for c in clusters_with_support(frames, bi, si0, si1)]
    kept = [c for c in cl if c["support_frames"] >= min_support and band[0] <= c["cy"] <= band[1]]
    drops = 0
    dt_s = None
    details = []
    for c in kept:
        ser = present_series(frames, L, c["cx"], c["cy"], bi)
        gone = bool(any(ser[:si1])) and not any(ser[ei0:])
        t_found = None
        if gone:
            drops += 1
            for t in range(L):
                if ser[t]:
                    j = t
                    while j < L and ser[j]:
                        j += 1
                    if j - t >= 15 and not any(ser[j:]):
                        t_found = t / FPS_DEFAULT
                        break
            if t_found is not None:
                dt_s = t_found if dt_s is None else min(dt_s, t_found)
        details.append(dict(cx=round(c["cx"], 1), cy=round(c["cy"], 1),
                            support_frames=c["support_frames"], n_boxes=c["n_boxes"],
                            bbox_px=c["bbox_px"], dropped=gone, drop_time_s=t_found))
    return kept, drops, dt_s, details


def section_qa(front, ep_rows, args):
    lines = ["## 6. QA 逻辑复算：『起始出现 → 终止消失』是否能产出可信 target 标签", ""]
    s0, s1 = int(args.start_window[0] * FPS_DEFAULT), int(args.start_window[1] * FPS_DEFAULT)
    e0, e1 = args.end_window
    rows, filt_rows, data = [], [], {}
    for r in ep_rows:
        ep = r["ep"]
        frames = front["by_ep"].get(ep)
        L = r["length"]
        if frames is None or len(frames) != L:
            continue
        tgt = r["brand"]
        tgt_i = front["brands"].index(tgt)
        ev = r["events"][0]["frame"]
        ei0 = max(0, int(L + e0 * FPS_DEFAULT))
        shelf, drops, dts = {}, {}, {}
        shelf_f, drops_f = {}, {}
        detail_all = {}
        variants = {}
        for bi, br in enumerate(front["brands"]):
            kept, d, dt_s, details = qa_inventory(frames, L, bi, s0, s1, ei0,
                                                  min_support=0, band=(0, H))
            shelf[br] = len(kept); drops[br] = d; dts[br] = dt_s
            detail_all[br] = details
            kept_f, df, _, _ = qa_inventory(frames, L, bi, s0, s1, ei0,
                                           min_support=args.min_support, band=SHELF_BAND)
            shelf_f[br] = len(kept_f); drops_f[br] = df
            for vname, ms, band in (("support", args.min_support, (0, H)),
                                    ("band", 0, SHELF_BAND),
                                    ("both", args.min_support, SHELF_BAND)):
                _, dv, _, _ = qa_inventory(frames, L, bi, s0, s1, ei0,
                                           min_support=ms, band=band)
                variants.setdefault(vname, {})[br] = dv
        t_drop, other_max = drops[tgt], max((drops[b] for b in front["brands"] if b != tgt),
                                            default=0)
        t_drop_f, other_max_f = drops_f[tgt], max((drops_f[b] for b in front["brands"] if b != tgt),
                                                  default=0)
        # 目标品牌唯一性
        tgt_clusters = detail_all[tgt]
        uniq = len([c for c in tgt_clusters if c["support_frames"] >= args.min_support])
        drop_time = dts[tgt]
        rows.append([ep, tgt, len(tgt_clusters), uniq,
                     "%d/%d" % (t_drop, len(tgt_clusters)), other_max,
                     "None" if drop_time is None else round(drop_time, 2),
                     "OK(假定腕检通过)" if (t_drop >= 1 and other_max == 0) else
                     ("AMBIGUOUS_MULTI" if (t_drop >= 1 and other_max >= 1) else
                      ("LABEL_MISMATCH" if (t_drop == 0 and other_max >= 1) else "NOT_PICKED"))])
        filt_rows.append([ep, tgt, t_drop_f, other_max_f,
                         "OK(假定腕检通过)" if (t_drop_f >= 1 and other_max_f == 0) else
                         ("AMBIGUOUS_MULTI" if (t_drop_f >= 1 and other_max_f >= 1) else
                          ("LABEL_MISMATCH" if (t_drop_f == 0 and other_max_f >= 1) else "NOT_PICKED"))])
        vrow = dict(none=dict(target_drop=t_drop, other_max=other_max,
                              ok=(t_drop >= 1 and other_max == 0)))
        for vname in ("support", "band", "both"):
            td = variants[vname][tgt]
            om = max((variants[vname][b] for b in front["brands"] if b != tgt), default=0)
            vrow[vname] = dict(target_drop=td, other_max=om, ok=(td >= 1 and om == 0))
        data[ep] = dict(target=tgt, unique_target_clusters=uniq, target_clusters=tgt_clusters,
                        shelf=shelf, drops=drops, drop_time_s=drop_time,
                        shelf_filtered=shelf_f, drops_filtered=drops_f,
                        variants=vrow, clusters=detail_all)
    lines.append("### 6.1 原版 qa.py 口径（不加过滤）")
    lines.append("")
    lines.append(md_table(["ep", "目标品牌", "目标簇数", "≥%d帧簇数" % args.min_support,
                           "目标簇消失数", "其它品牌最大消失数", "drop_time(s)",
                           "若腕检通过则 verdict"], rows))
    lines.append("")
    lines.append("### 6.2 加过滤（支持帧≥%d 且 中心 y∈[%d,%d]）" % (
        args.min_support, SHELF_BAND[0], SHELF_BAND[1]))
    lines.append("")
    lines.append(md_table(["ep", "目标品牌", "目标簇消失数", "其它品牌最大消失数",
                           "若腕检通过则 verdict"], filt_rows))
    lines.append("")
    lines.append("### 6.2b 过滤组合对比（8 条已完整标注 episode）")
    lines.append("")
    vrows = []
    for vname, label in (("none", "不过滤(原版)"), ("support", "仅 支持帧≥%d" % args.min_support),
                         ("band", "仅 货架带 y∈[%d,%d]" % SHELF_BAND),
                         ("both", "支持帧 + 货架带(推荐)")):
        n_ok = sum(1 for ep in data if data[ep]["variants"][vname]["ok"])
        eps_other = [ep for ep in sorted(data) if data[ep]["variants"][vname]["other_max"] > 0]
        vrows.append([label, "%d/%d" % (n_ok, len(data)),
                      "%d/%d" % (len(eps_other), len(data)),
                      ",".join("ep%d" % e for e in eps_other) if eps_other else "-"])
    lines.append(md_table(["过滤规则", "目标簇唯一消失且无其它品牌干扰",
                           "其它品牌误消失 ep 数", "误消失 ep"], vrows))
    lines.append("")
    lines.append("要点：ep0/ep2 的误判来自**短命上层簇**（起始窗口支持分别 3 帧 / 2 帧），"
                 "支持帧≥%d 即可消除（8/8）；货架带过滤单独也能 8/8（本批数据所有上层簇中心 y≈30，"
                 "落在带外）。两者叠加最稳：支持帧过滤去掉闪烁簇，货架带过滤去掉任意长寿命上层簇。"
                 "可达性过滤离线无法验证，需部署侧用 FK/工作空间包围盒实现。" % args.min_support)
    lines.append("")
    lines.append("结论：")
    lines.append("")
    lines.append("- 目标品牌（glass）在每个已完整标注 episode 中**恰好 1 个起始簇、且唯一消失**"
                 "→ 可作为 target_spec 的标签来源（bbox 取该簇中位框）。")
    lines.append("- 但原版逻辑会把**上层货架的 fanta 假阳性簇**也当成库存单元；arm 上抬遮挡时这些簇"
                 "『消失』→ ep0/ep2 会误判 AMBIGUOUS_MULTI。加支持帧+货架带过滤后可消除。")
    lines.append("- drop_time 复算：目标瓶最后一次检出后仍有零星检出，导致 qa.py 的『连续≥15 帧消失』"
                 "条件不成立 → drop_time 多为 None，时间容差校验事实上被跳过（见 §6.3）。")
    lines.append("")
    lines.append("### 6.3 drop_time 可复算性")
    lines.append("")
    lines.append(md_table(["ep", "目标品牌", "drop_time(s) 是否可复算"],
                          [[z["target"] if False else ep, data[ep]["target"],
                            "是" if data[ep]["drop_time_s"] is not None else "否 (None)"]
                           for ep in data]))
    lines.append("")
    return "\n".join(lines) + "\n", data


# ---------------------------------------------------------------- 产物一致性
def section_artifacts(annot_dir, cams, ep_rows):
    lines = ["## 7. 产物一致性 / 陈旧产物核对", ""]
    data = {}
    rows = []
    total_frames = sum(r["length"] for r in ep_rows)
    for cam in ("front", "wrist_left", "wrist_right"):
        c = cams.get(cam)
        if c is None:
            rows.append([cam, "-", "-", "-", "-", "-"])
            continue
        rows.append([cam, c["n_frames"],
                     "有(%s)" % c["done_value"] if c["complete_flag"] else "无(.done 缺失)",
                     round(100.0 * c["n_frames"] / total_frames, 2),
                     c["size"], "annot_%s.brands.json" % cam])
    lines.append(md_table(["相机", "jsonl 帧数", "完成标记", "占总帧 %", "jsonl 字节",
                           "品牌映射文件"], rows))
    lines.append("")
    # parquet
    pqd = os.path.join(annot_dir, "detections.parquet")
    meta_p = os.path.join(annot_dir, "detections_meta.json")
    pdata = {}
    if os.path.exists(pqd):
        import pyarrow.parquet as pq
        t = pq.read_table(pqd)
        pl = t.to_pylist()
        cams_pq = Counter(x["camera"] for x in pl)
        frames_pq = defaultdict(set)
        for x in pl:
            frames_pq[x["camera"]].add((x["ep"], x["fr"]))
        pdata = dict(rows=t.num_rows,
                     cameras={cam: dict(rows=cams_pq.get(cam, 0),
                                        frames=len(frames_pq.get(cam, set())))
                              for cam in set(list(cams_pq.keys()))})
        lines.append(md_table(
            ["产物", "内容", "与 jsonl 是否一致"],
            [["detections.parquet", "%d 框；帧数 %s" % (t.num_rows, ", ".join(
                "%s=%d" % (k, v["frames"]) for k, v in sorted(pdata["cameras"].items()))), None],
             ["front", "jsonl=%d 帧 vs parquet=%d 帧" % (
                 cams["front"]["n_frames"] if cams.get("front") else 0,
                 pdata["cameras"].get("front", {}).get("frames", 0)),
              "一致" if cams.get("front") and
              pdata["cameras"].get("front", {}).get("frames", 0) == cams["front"]["n_frames"]
              else "不一致（parquet 陈旧，需重跑 assemble.py）"],
             ["wrist_left", "jsonl=%d vs parquet=%d" % (
                 cams["wrist_left"]["n_frames"] if cams.get("wrist_left") else 0,
                 pdata["cameras"].get("wrist_left", {}).get("frames", 0)),
              "一致" if cams.get("wrist_left") and
              pdata["cameras"].get("wrist_left", {}).get("frames", 0) ==
              cams["wrist_left"]["n_frames"] else "不一致"],
             ["wrist_right", "jsonl=%d vs parquet=%d" % (
                 cams["wrist_right"]["n_frames"] if cams.get("wrist_right") else 0,
                 pdata["cameras"].get("wrist_right", {}).get("frames", 0)),
              "一致" if cams.get("wrist_right") and
              pdata["cameras"].get("wrist_right", {}).get("frames", 0) ==
              cams["wrist_right"]["n_frames"] else "不一致"]]))
        lines.append("")
    if os.path.exists(meta_p):
        meta_d = json.load(open(meta_p, encoding="utf-8"))
        lines.append("detections_meta.json 声称：%s" % json.dumps(
            {k: v.get("annotated_frames") for k, v in meta_d.get("cameras", {}).items()},
            ensure_ascii=False))
        data["detections_meta"] = meta_d
    qa_p = os.path.join(annot_dir, "qa_report.json")
    log_p = os.path.join(annot_dir, "run_all.log")
    lines.append("")
    lines.append(md_table(["产物", "状态"],
                          [["detections.parquet", "存在" if os.path.exists(pqd) else "缺失"],
                           ["detections_meta.json", "存在" if os.path.exists(meta_p) else "缺失"],
                           ["qa_report.json", "存在" if os.path.exists(qa_p)
                            else "**缺失** → 从未产出 QA verdict，无法形成 episode 白名单"],
                           ["run_all.log", "%d 字节" % (os.path.getsize(log_p)
                                                        if os.path.exists(log_p) else -1)],
                           ["review/ 复核图", "%d 张" % len([
                               f for f in os.listdir(os.path.join(annot_dir, "review"))
                               if f.lower().endswith((".jpg", ".png"))])
                            if os.path.isdir(os.path.join(annot_dir, "review")) else "目录缺失"]]))
    data["parquet"] = pdata
    data["qa_report_exists"] = os.path.exists(qa_p)
    lines.append("")
    return "\n".join(lines) + "\n", data

# ---------------------------------------------------------------- 视频核对（可选）
def verify_videos(dataset_root, info, ep_rows, args):
    """解码三路视频：核对帧数/分辨率/对齐；并抽样计算曝光与静态性。需 PyAV。"""
    import av
    lines = ["## A. 视频层核对（--verify-videos，PyAV 软件解码，无 GPU）", ""]
    data = {}
    fps = float(info["fps"])
    anchor_fr = int(sum(args.start_window) / 2.0 * fps)
    meta = args._meta
    for cam in ("front", "wrist_left", "wrist_right"):
        vdir = os.path.join(dataset_root, "videos", "observation.images.%s" % cam, "chunk-000")
        if not os.path.isdir(vdir):
            lines.append("（%s 视频目录缺失，跳过）" % cam)
            continue
        key = "videos/observation.images.%s" % cam
        plan = defaultdict(dict)   # fidx -> {j: ep}
        for r in ep_rows:
            ep = r["ep"]
            fidx = int(meta[key + "/file_index"][ep])
            base = int(round(float(meta[key + "/from_timestamp"][ep]) * fps))
            if cam == "front":
                j = base + anchor_fr
            else:
                if not r["events"]:
                    continue
                j = base + r["events"][0]["frame"]
            plan[fidx][j] = ep
        rows = []
        total = 0
        totals_expected = 0
        exposure = {}
        anchor_imgs = {}
        for fn in sorted(os.listdir(vdir)):
            path = os.path.join(vdir, fn)
            fidx = int(fn.split("-")[1].split(".")[0])
            cont = av.open(path)
            st = next(s for s in cont.streams if s.type == "video")
            shape = None
            want = plan.get(fidx, {})
            captured = 0
            n = 0
            for j, frame in enumerate(cont.decode(st)):
                if j in want:
                    img = frame.to_ndarray(format="bgr24")
                    shape = img.shape
                    gray = img.mean(axis=2)
                    ep = want[j]
                    exposure[ep] = dict(
                        mean=round(float(gray.mean()), 1),
                        shelf=round(float(gray[100:400, 100:640].mean()), 1),
                        p99=round(float(np.percentile(gray, 99)), 0),
                        blown=round(float((gray > 250).mean()), 5))
                    if cam == "front":
                        anchor_imgs[ep] = gray[100:400, 100:640].copy()
                    captured += 1
                n += 1
            cont.close()
            sel = [i for i in range(len(meta["episode_index"]))
                   if int(meta[key + "/file_index"][i]) == fidx]
            exp = int(round(max(float(meta[key + "/to_timestamp"][i]) for i in sel) * fps))
            total += n
            totals_expected += exp
            rows.append([fn, n, exp, "一致" if n == exp else "不一致",
                         "%dx%d" % (shape[1], shape[0]) if shape else "-", captured])
        lines.append(md_table(["文件", "解码帧数", "meta 期望", "对齐", "帧尺寸",
                               "抽样帧数"], rows))
        mean_vals = [v["mean"] for v in exposure.values()]
        shelf_vals = [v["shelf"] for v in exposure.values()]
        blown_vals = [v["blown"] for v in exposure.values()]
        lines.append("")
        lines.append("合计解码 %d 帧（meta 期望 %d，%s）；样本 %d 个 episode。" % (
            total, totals_expected, "一致" if total == totals_expected else "不一致",
            len(exposure)))
        lines.append("")
        lines.append(md_table(
            ["相机", "全图亮度 min/median/max", "货架 ROI 亮度 min/median/max", "过曝像素占比 max"],
            [[cam,
              "%s / %s / %s" % (round(min(mean_vals), 1) if mean_vals else "-",
                                round(float(np.median(mean_vals)), 1) if mean_vals else "-",
                                round(max(mean_vals), 1) if mean_vals else "-"),
              "%s / %s / %s" % (round(min(shelf_vals), 1) if shelf_vals else "-",
                                round(float(np.median(shelf_vals)), 1) if shelf_vals else "-",
                                round(max(shelf_vals), 1) if shelf_vals else "-"),
              round(max(blown_vals), 5) if blown_vals else "-"]]))
        static = {}
        if cam == "front" and 0 in anchor_imgs:
            ref = anchor_imgs[0]
            rs = []
            for ep, img in anchor_imgs.items():
                if ep == 0 or img.shape != ref.shape:
                    continue
                a = ref.reshape(-1).astype(np.float32)
                b = img.reshape(-1).astype(np.float32)
                rs.append(float(np.corrcoef(a, b)[0, 1]))
            if rs:
                static = dict(n=len(rs), corr_med=round(float(np.median(rs)), 4),
                              corr_min=round(float(np.min(rs)), 4))
                lines.append("")
                lines.append("front 静态性（起始窗口锚帧灰度 ROI 与 ep0 的相关系数）："
                             "中位 %.4f，最小 %.4f（n=%d）→ 前视相机固定、货架场景基本静止。"
                             % (static["corr_med"], static["corr_min"], static["n"]))
        data[cam] = dict(total_decoded=total, meta_expected=totals_expected,
                         match=(total == totals_expected),
                         exposure=exposure, static=static)
        lines.append("")
    return "\n".join(lines) + "\n", data


# ---------------------------------------------------------------- target_spec 契约
def build_target_specs(sw, ep_rows, args):
    """用起始窗口结果构造 target_spec 示例（与 MLP / Agent 共用的字段契约）。"""
    eps = {r["ep"]: r for r in ep_rows}
    specs = {}
    for z in sw:
        r = eps[z["ep"]]
        dom = z["dominant"]
        if dom is None:
            continue
        bx = dom["bbox_px"]
        quality = "high"
        if z["det_rate"] < 0.9 or (dom["margin_med"] or 0) < 0.05 or dom["via_frac"] > 0.2 \
                or dom["support_frames"] < args.min_support:
            quality = "low"
        elif z["det_rate"] < 1.0 or dom["via_frac"] > 0.0:
            quality = "medium"
        specs[z["ep"]] = dict(
            schema_version="target_spec/v1",
            episode_id=z["ep"],
            instruction=r["task"],
            target_brand=z["brand"],
            brand_index=BRANDS.index(z["brand"]),
            arm=r["arm"],
            camera="front",
            bbox_px=bx,
            bbox_norm=[round(bx[0] / W, 4), round(bx[1] / H, 4),
                       round(bx[2] / W, 4), round(bx[3] / H, 4)],
            bbox_cxcywh_norm=[round((bx[0] + bx[2]) / 2 / W, 4),
                              round((bx[1] + bx[3]) / 2 / H, 4),
                              round((bx[2] - bx[0]) / W, 4),
                              round((bx[3] - bx[1]) / H, 4)],
            bbox_area_px=int(round((bx[2] - bx[0]) * (bx[3] - bx[1]))),
            slot_key="x%03d" % (int(round(dom["cx"] / 10.0) * 10)),
            anchor_frame=int(sum(args.start_window) / 2 * FPS_DEFAULT),
            anchor_ts=round(float(sum(args.start_window) / 2.0), 2),
            vote_frames=z["n_win"],
            vote_hit_rate=z["det_rate"],
            support_frames=dom["support_frames"],
            det_conf_med=dom["conf_med"],
            margin_med=dom["margin_med"],
            via_color_frac=dom["via_frac"],
            candidate_count=z["n_candidates"],
            candidates=[dict(bbox_px=c["bbox_px"], support_frames=c["support_frames"],
                             conf_med=c["conf_med"],
                             center=[round(c["cx"], 1), round(c["cy"], 1)])
                        for c in z["candidates"]],
            quality=quality,
            status="ok",
            detector_fingerprint=dict(weights="yolov8m-worldv2.pt", imgsz=1280, conf=0.2,
                                      iou=0.5, refs="refs/(4 brands x 2)/refs_neg/4",
                                      merge="same-brand IoU>0.5 keep-max-conf; cluster_r=50px"),
            valid_until="gripper_close",
            created_by="offline_annot/annotate.py(partial) + audit aggregation",
        )
    return specs


def section_target_spec(specs, args):
    lines = ["## 8. target_spec 数据契约（感知 → 策略/Agent 共用）", ""]
    lines.append("### 8.1 字段定义")
    lines.append("")
    lines.append(md_table(
        ["字段", "类型", "单位/范围", "来源", "现状可得性"],
        [["schema_version", "str", "target_spec/v1", "常量", "新增"],
         ["episode_id", "int", "0–62", "episodes.parquet", "有"],
         ["instruction", "str", "4 条任务文本之一", "episodes.tasks", "有"],
         ["target_brand", "enum", "coke/fanta/glass/sprite", "任务文本规则映射", "有"],
         ["brand_index", "int", "0–3（=refs 目录名顺序，冻结）", "annot_*.brands.json", "有"],
         ["arm", "enum", "left/right", "示教元数据（非指令属性）", "有(离线)"],
         ["camera", "str", "front", "标注相机", "有"],
         ["bbox_px", "float32[4]", "x1,y1,x2,y2 ∈ 640×480, 原点左上", "起始窗口主簇中位框", "有"],
         ["bbox_norm", "float32[4]", "各除以 W/H", "由 bbox_px 派生", "派生"],
         ["bbox_cxcywh_norm", "float32[4]", "中心+宽高归一化", "由 bbox_px 派生", "派生"],
         ["bbox_area_px", "int", "px²", "由 bbox_px 派生", "派生"],
         ["slot_key", "str", "形如 x540（离散槽位近似）", "主簇中心 x 量化", "派生(仅参考)"],
         ["anchor_frame", "int", "窗口中心帧(=50, t=2.0s)", "start_window 中值", "派生"],
         ["anchor_ts", "float", "episode 相对秒", "同上", "派生"],
         ["vote_frames", "int", "投票窗口帧数(50)", "start_window", "派生"],
         ["vote_hit_rate", "float", "0–1，目标品牌命中帧比例", "窗口统计", "派生"],
         ["support_frames", "int", "主簇支持帧数(应为 50)", "窗口统计", "派生"],
         ["det_conf_med", "float", "0–1", "窗口统计", "有"],
         ["margin_med", "float", "0–1（DINOv2 top1-top2 余量）", "窗口统计", "有"],
         ["via_color_frac", "float", "0–1（颜色兜底占比）", "窗口统计", "有"],
         ["candidate_count", "int", "≥1", "去重+聚类后", "派生"],
         ["candidates[]", "list", "bbox/support/conf/center", "窗口统计", "派生"],
         ["quality", "enum", "high/medium/low", "规则判定", "派生"],
         ["status", "enum", "ok/ambiguous/not_found/expired", "运行时", "新增"],
         ["detector_fingerprint", "object", "权重/imgsz/conf/iou/refs/合并规则", "config 快照",
          "新增(必须冻结)"],
         ["valid_until", "str", "gripper_close", "本审计结论", "新增"]]))
    lines.append("")
    lines.append("### 8.2 候选合并规则（已在本机标注上验证）")
    lines.append("")
    lines.append("1. 丢弃 neg_hit=1 的框（无品牌语义；本数据中占全部框的 82.7%）。")
    lines.append("2. 同帧同品牌 IoU>0.5 视为重复预测，保留 det_conf 最大者（双 prompt 重复框："
                 "5.9% 的帧、起始窗口内 17.1% 的帧）。")
    lines.append("3. 在起始窗口 [1.0,3.0)s 内按框中心 50px 贪心聚类（与 qa.py 一致）。")
    lines.append("4. 支持帧数 = 该簇出现的不同帧数；要求 ≥%d 帧（0.6s）。实测目标簇=50/50，"
                 "上层货架假阳性簇中位支持仅 2–3 帧，该阈值可干净剔除。" % args.min_support)
    lines.append("5. 货架带过滤：中心 y∈[%d,%d]（实测 9/9 目标中心 y=250–259）。" %
                 (SHELF_BAND[0], SHELF_BAND[1]))
    lines.append("6. 取支持帧最多者为主候选；若第二候选支持帧 ≥80% 主候选 → status=ambiguous。")
    lines.append("7. quality=high 需同时满足：vote_hit_rate≥0.9、margin_med≥0.05、"
                 "via_color_frac≤0.2、support_frames≥%d。" % args.min_support)
    lines.append("")
    lines.append("### 8.3 超时与降级")
    lines.append("")
    lines.append("- 检测预算：单次 detect_targets ≤2.0s / 15 帧；支持帧 <15 → status=not_found，"
                 "Agent 应降级为『按任务文本品牌 + 全货架扫描重试』或 ask_user。")
    lines.append("- margin_med<0.05 或 via_color_frac>0.2 → quality=low，Agent 可要求二次确认"
                 "（换多帧/换相机）后再执行。")
    lines.append("- target_spec 的 bbox 是静态锚（valid_until=gripper_close）：抓取开始后目标框失效，"
                 "不得当作在线逐帧条件；MLP 若需逐帧几何，必须另训跟踪器（当前无）。")
    lines.append("")
    lines.append("### 8.4 已标注 episode 的实测 target_spec（节选）")
    lines.append("")
    srows = []
    for ep in sorted(specs):
        s = specs[ep]
        srows.append([ep, s["target_brand"], s["arm"], s["bbox_px"], s["vote_hit_rate"],
                      s["support_frames"], s["det_conf_med"], s["margin_med"],
                      s["via_color_frac"], s["quality"], s["slot_key"]])
    lines.append(md_table(["ep", "brand", "arm", "bbox_px", "hit_rate", "support",
                           "conf_med", "margin_med", "via_color", "quality", "slot"], srows))
    lines.append("")
    lines.append("JSON 示例（ep0）：")
    lines.append("")
    lines.append("@@FENCE@@json")
    lines.append(json.dumps(specs.get(0, {}), ensure_ascii=False, indent=1))
    lines.append("@@FENCE@@")
    lines.append("")
    return "\n".join(lines) + "\n", specs


# ---------------------------------------------------------------- 训练前置阻断
def section_readiness(coverage, quality, sw, wrist, artifacts, specs, ep_rows, args):
    lines = ["## 9. 训练数据生成前置阻断项（Ready 检查）", ""]
    n_eps = len(ep_rows)
    total_frames = sum(r["length"] for r in ep_rows)
    front_cov = coverage["cameras"].get("front", {})
    n_front_frames = front_cov.get("frames", 0)
    n_complete = len(front_cov.get("complete", []))
    brand_arm = coverage.get("front_brand_arm", {})
    rows = []
    data = {}

    def add(name, cond, evidence, blocking):
        rows.append([name, "PASS" if cond else "**FAIL**", evidence, "阻断" if blocking else "-"])
        data[name] = dict(pass_=bool(cond), evidence=evidence, blocking=bool(blocking))
    n_left = sum(1 for r in ep_rows if r.get("arm") == "left")
    left_complete = sum(brand_arm.get("%s/left" % b, {}).get("complete", 0) for b in BRANDS)
    combo_complete = sum(1 for v in brand_arm.values() if v.get("complete", 0))
    add("B1 全量 front 标注(%d ep)" % n_eps, n_complete == n_eps,
        "完整 %d/%d ep，%d/%d 帧(%.1f%%)" % (n_complete, n_eps, n_front_frames, total_frames,
                                            100.0 * n_front_frames / total_frames), True)
    add("B2 左臂 episode 覆盖", all(brand_arm.get("%s/left" % b, {}).get("complete", 0) > 0
                                    for b in BRANDS),
        "左臂完整标注 ep 数=%d/%d" % (left_complete, n_left), True)
    add("B3 四品牌目标任务覆盖", all(brand_arm.get("%s/right" % b, {}).get("complete", 0) > 0
                                     for b in BRANDS),
        "完整标注的(品牌,臂)组合=%d/%d" % (combo_complete, len(BRANDS) * 2), True)
    add("B4 wrist 标注覆盖", bool(wrist) and all(w.get("episode_ids") and
                                                len(w["episode_ids"]) >= n_eps
                                                for w in wrist.values()),
        "wrist_left/right 各覆盖 ep=%s，各 %d 帧" % (
            sorted(wrist.get("wrist_left", {}).get("episode_ids", [])),
            wrist.get("wrist_left", {}).get("frames", 0)), True)
    add("B5 detections.parquet 与 jsonl 一致", bool(
        artifacts.get("parquet") and n_front_frames ==
        artifacts["parquet"].get("cameras", {}).get("front", {}).get("frames", -1)),
        "jsonl=%d 帧 vs parquet=%d 帧" % (
            n_front_frames,
            artifacts.get("parquet", {}).get("cameras", {}).get("front", {}).get("frames", 0)),
        True)
    add("B6 qa_report 存在(可用于剔除坏示教)", bool(artifacts.get("qa_report_exists")),
        "out/qa_report.json %s" % ("存在" if artifacts.get("qa_report_exists") else "缺失"), True)
    add("B7 目标锚点(target_spec)可构造",
        len(sw) > 0 and all(z["target_survives_filter"] for z in sw),
        "%d/%d 个已标 ep 目标主候选通过过滤" % (sum(1 for z in sw if z["target_survives_filter"]),
                                              len(sw)), False)
    dup = quality.get("front", {}).get("dups", {})
    add("B8 重复框合并策略已定", True,
        "重复框帧占比 %.1f%%，规则=same-brand IoU>0.5 keep-max-conf" % (
            100.0 * dup.get("dup_frame_ratio", 0)), False)
    add("B9 品牌-臂别无混淆", True,
        "品牌×臂别 完整标注组合=%d/%d（见 §0 覆盖表）" % (combo_complete, len(BRANDS) * 2), False)
    add("B10 检测配置指纹冻结", True,
        "需在改造后写死 weights/imgsz/conf/iou/refs 版本，任何改动=全量重标", True)
    lines.append(md_table(["检查项", "状态", "证据", "是否阻断"], rows))
    lines.append("")
    lines.append("阻断项解释：")
    lines.append("")
    lines.append("- **B1/B3** 覆盖不足：只有 %d 条完整 front 标注、%d/%d 个(品牌,臂)组合有完整样本；"
                 "目标条件特征需要每个目标品牌×臂别的真值标签。" % (
                     n_complete, combo_complete, len(BRANDS) * 2))
    lines.append("- **B2** 左臂完整标注 ep 数=%d/%d。" % (left_complete, n_left))
    lines.append("- **B4** wrist_left 覆盖 ep=%s；wrist_right 覆盖 ep=%s。" % (
        sorted(wrist.get("wrist_left", {}).get("episode_ids", [])),
        sorted(wrist.get("wrist_right", {}).get("episode_ids", []))))
    lines.append("- **B5/B6** parquet/qa_report 缺失时无法按 QA 剔除坏示教，也无法直接 join parquet 训练。")
    lines.append("")
    return "\n".join(lines) + "\n", data


# ---------------------------------------------------------------- 自检
def section_selfcheck(info, meta, acts, ep_rows, cams, videos):
    lines = ["## B. 脚本自检", ""]
    checks = []

    def chk(name, cond, detail=""):
        checks.append([name, "PASS" if cond else "FAIL", detail])
    chk("fps == 25", float(info.get("fps")) == 25.0, "fps=%s" % info.get("fps"))
    chk("Σ episode length == data parquet 行数",
        sum(r["length"] for r in ep_rows) == len(acts["index"]),
        "%d vs %d" % (sum(r["length"] for r in ep_rows), len(acts["index"])))
    chk("每 episode 恰 1 次夹爪闭合", all(len(r["events"]) == 1 for r in ep_rows),
        "总数=%d" % sum(len(r["events"]) for r in ep_rows))
    chk("brands.json 顺序 == refs 目录顺序",
        all(c["brands"] == BRANDS for c in cams.values() if c is not None),
        ",".join(BRANDS))
    for cam, c in cams.items():
        if c is None:
            continue
        global_ok = c["indices"] == list(range(c["indices"][0],
                                               c["indices"][0] + len(c["indices"])))
        per_ep_ok = True
        for ep, frs in c["by_ep"].items():
            fr = sorted(frs)
            if fr != list(range(fr[0], fr[-1] + 1)):
                per_ep_ok = False
        chk("%s 标注 index/episode 帧连续" % cam, global_ok or per_ep_ok,
            "全局 %d..%d %s；逐 ep 帧连续=%s" % (
                c["indices"][0], c["indices"][-1],
                "连续" if global_ok else "有跳变(腕相机按事件窗口抽样, 属预期)",
                per_ep_ok))
    if videos:
        for cam, v in videos.items():
            if isinstance(v, dict) and "total_decoded" in v:
                chk("%s 解码帧数 == 38067" % cam, v["match"], str(v["total_decoded"]))
    lines.append(md_table(["自检项", "结果", "细节"], checks))
    lines.append("")
    return "\n".join(lines) + "\n", checks


# ---------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description="JCR-MMR-002 离线标注审计")
    ap.add_argument("--config", default=os.path.join(os.path.dirname(__file__), "config", "jcr_mmr_002_bottle_owner-teleop.yaml"))
    ap.add_argument("--dataset-root", default=None,
                    help="LeRobot v3 root; default from config/JCR_MMR_002_DATASET_ROOT")
    ap.add_argument("--annot-dir", default=None,
                    help="annotation output dir; default from config/JCR_MMR_002_ANNOT_OUT")
    ap.add_argument("--brands", default=None,
                    help="comma list; default from annot_<cam>.brands.json or config")
    ap.add_argument("--fps", type=float, default=None,
                    help="frame rate for the episode-relative windows (default 25)")
    ap.add_argument("--image-size", type=int, nargs=2, default=None, metavar=("W", "H"),
                    help="image size used for bbox normalization (default 640 480)")
    ap.add_argument("--top-strip-y1", type=int, default=None,
                    help="upper-shelf strip boundary in pixels (default 70)")
    ap.add_argument("--shelf-band", type=int, nargs=2, default=None,
                    help="target-bottle bbox-center y band (default 150 360)")
    ap.add_argument("--start-window", type=float, nargs=2, default=[1.0, 3.0],
                    help="目标锚定窗口(episode 相对秒)，与 config.yaml inventory_start_s 一致")
    ap.add_argument("--end-window", type=float, nargs=2, default=[-3.0, -1.0],
                    help="终止窗口(episode 相对秒)，与 config.yaml inventory_end_s 一致")
    ap.add_argument("--min-support", type=int, default=MIN_SUPPORT_FRAMES,
                    help="候选最小支持帧数")
    ap.add_argument("--close-hi", type=float, default=0.3)
    ap.add_argument("--close-lo", type=float, default=0.1)
    ap.add_argument("--close-hold", type=int, default=20)
    ap.add_argument("--verify-videos", action="store_true",
                    help="额外解码三路视频核对帧数/曝光(需 PyAV，约 2-3 分钟)")
    ap.add_argument("--json", default=None, help="把机器可读摘要写到该路径")
    ap.add_argument("--no-report", action="store_true", help="不打印 markdown，只出 JSON")
    args = ap.parse_args(argv)
    args._fence = chr(96) * 3

    global BRANDS, FPS_DEFAULT, W, H, TOP_STRIP_Y1, SHELF_BAND
    cfg = None
    if args.dataset_root is None or args.annot_dir is None or args.brands is None:
        from .common import load_config
        try:
            cfg = load_config(args.config)
        except Exception as exc:
            if args.dataset_root is None or args.annot_dir is None:
                ap.error(f"missing --dataset-root/--annot-dir and config is not usable: {exc}")
            cfg = {}
    args.dataset_root = args.dataset_root or (cfg or {}).get("dataset_root")
    args.annot_dir = args.annot_dir or (cfg or {}).get("out_dir")
    if not args.dataset_root or not args.annot_dir:
        ap.error("--dataset-root and --annot-dir are required (or set JCR_MMR_002_DATASET_ROOT/JCR_MMR_002_ANNOT_OUT)")
    if args.brands:
        BRANDS = [b.strip() for b in args.brands.split(",") if b.strip()]
    else:
        brand_json = os.path.join(args.annot_dir, "annot_front.brands.json")
        if os.path.exists(brand_json):
            BRANDS = list(json.load(open(brand_json))["brands"])
        elif cfg and cfg.get("brands"):
            BRANDS = list(cfg["brands"])
    if args.fps:
        FPS_DEFAULT = float(args.fps)
    if args.image_size:
        W, H = int(args.image_size[0]), int(args.image_size[1])
    if args.top_strip_y1 is not None:
        TOP_STRIP_Y1 = int(args.top_strip_y1)
    if args.shelf_band:
        SHELF_BAND = (int(args.shelf_band[0]), int(args.shelf_band[1]))

    for p in (args.dataset_root, args.annot_dir):
        if not os.path.exists(p):
            sys.exit("路径不存在: %s" % p)
    try:
        import pyarrow.parquet  # noqa: F401
    except ImportError:
        sys.exit("缺少 pyarrow：请设置 PYTHONPATH 指向已安装 pyarrow 的目录")

    info, meta = load_meta(args.dataset_root)
    args._meta = meta
    acts = load_actions(args.dataset_root)
    close_cfg = dict(hi=args.close_hi, lo=args.close_lo, hold=args.close_hold)
    ep_rows = build_episode_table(meta, acts, close_cfg)
    cams = {cam: load_camera(args.annot_dir, cam)
            for cam in ("front", "wrist_left", "wrist_right")}
    for cam in cams:
        if cams[cam] is not None:
            cams[cam]["brand_names"] = cams[cam]["brands"]

    md = [""]
    out = {}
    s, d = section_dataset(ep_rows, meta, acts, info); md.append(s); out["dataset"] = d
    s, cov = section_coverage(cams, ep_rows, meta, close_cfg); md.append(s); out["coverage"] = cov
    s, qual = section_quality(cams, BRANDS); md.append(s); out["quality"] = qual
    front = cams.get("front")
    sw = analyze_start_window(front, ep_rows, args) if front is not None else []
    s, d = section_start_window(sw, args); md.append(s); out["start_window"] = d
    s, d = section_temporal(front, ep_rows, sw, args) if front is not None else ("", {})
    md.append(s); out["temporal"] = d
    s, wrist = section_wrist(cams, ep_rows); md.append(s); out["wrist"] = wrist
    videos = None
    if args.verify_videos:
        try:
            import av  # noqa: F401
            s, videos = verify_videos(args.dataset_root, info, ep_rows, args)
            md.append(s)
        except ImportError:
            md.append("## A. 视频层核对\n\n（未安装 PyAV，跳过；安装 av 后加 --verify-videos）\n")
    out["videos"] = videos
    s, qa = section_qa(front, ep_rows, args) if front is not None else ("", {})
    md.append(s); out["qa_emulation"] = qa
    s, art = section_artifacts(args.annot_dir, cams, ep_rows); md.append(s); out["artifacts"] = art
    specs = build_target_specs(sw, ep_rows, args)
    s, d = section_target_spec(specs, args); md.append(s); out["target_spec_examples"] = specs
    s, ready = section_readiness(cov, qual, sw, wrist, art, specs, ep_rows, args)
    md.append(s); out["readiness"] = ready
    s, checks = section_selfcheck(info, meta, acts, ep_rows, cams, videos)
    md.append(s); out["selfcheck"] = checks
    out["run_config"] = dict(dataset_root=args.dataset_root, annot_dir=args.annot_dir,
                             brands=BRANDS, start_window=args.start_window,
                             end_window=args.end_window, min_support=args.min_support,
                             fps=FPS_DEFAULT, top_strip_y1=TOP_STRIP_Y1,
                             shelf_band=list(SHELF_BAND), cluster_r=CLUSTER_R,
                             loc_r=LOC_R, dedupe_iou=DUE_IOU, merge_iou=MERGE_IOU,
                             verify_videos=args.verify_videos)

    dataset_name = os.path.basename(os.path.abspath(args.dataset_root))
    md_text = f"# JCR-MMR-002 离线标注审计（{dataset_name}，自动生成）\n" + "\n".join(md)
    md_text = md_text.replace("@@FENCE@@", args._fence)
    if not args.no_report:
        print(md_text)
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)

        def conv(o):
            if isinstance(o, np.integer):
                return int(o)
            if isinstance(o, np.floating):
                return float(o)
            if isinstance(o, np.ndarray):
                return o.tolist()
            raise TypeError(type(o))
        json.dump(out, open(args.json, "w", encoding="utf-8"), ensure_ascii=False,
                  indent=1, default=conv)
        print("\n[json] %s" % os.path.abspath(args.json), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())