#!/usr/bin/env python3
"""HXE-E15: SAM3 top-K bottle candidates + target selection + DINOv2 match."""

from __future__ import annotations

import argparse
import base64
import io
import json
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

CLASSES = ["BE WTR", "Coca-Cola", "Sprite"]
CENTRE_BOX = (56, 56, 168, 168)


def centre50(rgb):
    h, w = rgb.shape[:2]
    return rgb[int(0.25 * h):int(0.75 * h), int(0.25 * w):int(0.75 * w)]


def centre_frac(rgb, frac):
    h, w = rgb.shape[:2]
    bw, bh = int(w * frac), int(h * frac)
    x0, y0 = (w - bw) // 2, (h - bh) // 2
    return rgb[y0:y0 + bh, x0:x0 + bw]


def crop_box(rgb, bbox, pad=0.08):
    h, w = rgb.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox]
    bw, bh = x2 - x1, y2 - y1
    x1, x2 = x1 - bw * pad, x2 + bw * pad
    y1, y2 = y1 - bh * pad, y2 + bh * pad
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(w, int(round(x2))), min(h, int(round(y2)))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    return rgb[y1:y2, x1:x2]


def iou(box, ref=CENTRE_BOX):
    x1, y1, x2, y2 = box
    rx1, ry1, rx2, ry2 = ref
    ix1, iy1 = max(x1, rx1), max(y1, ry1)
    ix2, iy2 = min(x2, rx2), min(y2, ry2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    a = max(1, (x2 - x1) * (y2 - y1))
    b = max(1, (rx2 - rx1) * (ry2 - ry1))
    return inter / (a + b - inter + 1e-9)


def class_from_folder(name: str):
    n = name.lower().replace("_", " ").replace("-", " ")
    if "be wtr" in n or "water" in n:
        return 0
    if "coca" in n or "coke" in n:
        return 1
    if "sprite" in n:
        return 2
    return None


def load_refs(root: Path, max_side=1280):
    out = []
    for d in sorted(root.iterdir()):
        if not d.is_dir():
            continue
        cls = class_from_folder(d.name)
        if cls is None:
            continue
        for p in sorted(list(d.glob("*.jpg")) + list(d.glob("*.jpeg")) + list(d.glob("*.png"))):
            img = Image.open(p).convert("RGB")
            img.thumbnail((max_side, max_side), Image.LANCZOS)
            out.append((cls, np.array(img), p.name, d.name))
    return out


def b64_png(rgb):
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def sam3_topk(rgb, url, top_k=5):
    body = json.dumps({"image_b64": b64_png(rgb), "sam_prompt": "bottle",
                       "top_k": top_k}).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r).get("candidates", [])


def sample_frames(z, per_class):
    labels, eps = z["label"], z["episode"]
    out = []
    for cls in range(3):
        e = sorted(set(int(x) for x in eps[labels == cls]))
        if len(e) > per_class:
            idx = np.linspace(0, len(e) - 1, per_class).round().astype(int)
            e = [e[i] for i in idx]
        for ep in e:
            idx = np.where((eps == ep) & (labels == cls))[0]
            out.append(int(idx[-1]))
    return out


def metrics(y_true, y_pred):
    from sklearn.metrics import confusion_matrix, f1_score
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "accuracy": float((np.asarray(y_true) == np.asarray(y_pred)).mean()),
        "per_class_recall": {name: float(cm[i, i] / cm[i].sum()) if cm[i].sum() else 0.0
                             for i, name in enumerate(CLASSES)},
        "confusion_matrix": cm.tolist(),
        "n": int(len(y_true)),
    }


def choose(strategy, cands):
    if not cands:
        return None
    if strategy == "top1":
        return cands[0]
    if strategy == "centre_iou":
        return max(cands, key=lambda c: c["iou"])
    if strategy == "dino":
        return max(cands, key=lambda c: c["conf"])
    if strategy == "dino_centre":
        return max(cands, key=lambda c: 0.7 * c["conf"] + 0.3 * c["iou"])
    if strategy == "dino_gate":
        gated = [c for c in cands if c["iou"] >= 0.1]
        return max(gated, key=lambda c: c["conf"]) if gated else max(cands, key=lambda c: c["iou"])
    raise ValueError(strategy)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-0826", required=True, type=Path)
    ap.add_argument("--cache-0902", required=True, type=Path)
    ap.add_argument("--ref-dir", required=True, type=Path)
    ap.add_argument("--url", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--per-class", type=int, default=20)
    ap.add_argument("--top-k", type=int, default=5)
    args = ap.parse_args()

    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14",
                           trust_repo=True, verbose=False).eval()
    if torch.cuda.is_available():
        model.cuda()
    tf = transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])

    @torch.no_grad()
    def embed(rgbs, batch=16):
        out = []
        device = next(model.parameters()).device
        for i in range(0, len(rgbs), batch):
            xs = torch.stack([tf(Image.fromarray(r)) for r in rgbs[i:i + batch]]).to(device)
            out.append(F.normalize(model(xs), dim=1).cpu())
        return torch.cat(out, dim=0).numpy()

    refs = load_refs(args.ref_dir)
    ref_crops, ref_labels, ref_meta = [], [], []
    for cls, rgb, name, folder in refs:
        cands = sam3_topk(rgb, args.url, top_k=1)
        crop = crop_box(rgb, cands[0]["bbox"]) if cands and cands[0].get("bbox") else None
        ref_crops.append(crop if crop is not None else centre_frac(rgb, 0.8))
        ref_labels.append(cls)
        ref_meta.append({"folder": folder, "file": name,
                         "score": cands[0]["score"] if cands else None,
                         "crop": "sam3" if crop is not None else "centre"})
    ref_labels = np.asarray(ref_labels)
    ref_feats = embed(ref_crops)
    proto = np.stack([F.normalize(torch.tensor(ref_feats[ref_labels == c].mean(axis=0)), dim=0).numpy()
                      for c in range(3)])

    strategies = ["top1", "centre_iou", "dino", "dino_centre", "dino_gate"]
    results = {"top_k": args.top_k, "per_class": args.per_class, "reference": ref_meta,
               "directions": {}}
    z = {"0826": np.load(args.cache_0826), "0902": np.load(args.cache_0902)}

    for sess, cache in z.items():
        idx = sample_frames(cache, args.per_class)
        per_strategy = {s: [] for s in strategies}
        centre_pred = []
        frames = []
        for i in idx:
            rgb = cache["wrist"][i]
            cands = sam3_topk(rgb, args.url, top_k=args.top_k)
            for c in cands:
                crop = crop_box(rgb, c["bbox"]) if c.get("bbox") else None
                c["crop"] = crop if crop is not None else centre50(rgb)
                c["iou"] = iou(c["bbox"]) if c.get("bbox") else 0.0
            if cands:
                feats = embed([c["crop"] for c in cands])
                sims = feats @ ref_feats.T
                for j, c in enumerate(cands):
                    scores = np.full(3, -1.0, dtype=np.float32)
                    for k in range(3):
                        cols = np.where(ref_labels == k)[0]
                        if len(cols):
                            scores[k] = sims[j, cols].max()
                    c["conf"] = float(scores.max())
                    c["pred"] = int(scores.argmax())
                    c["scores"] = [round(float(x), 4) for x in scores]
            chosen = {}
            for s in strategies:
                c = choose(s, cands)
                chosen[s] = c
                per_strategy[s].append(c["pred"] if c is not None else -1)
            cf = embed([centre50(rgb)])[0]
            cp = int((cf @ proto.T).argmax())
            centre_pred.append(cp)
            frames.append({"episode": int(cache["episode"][i]), "frame": int(cache["frame"][i]),
                           "candidates": [{k: v for k, v in c.items() if k != "crop"} for c in cands],
                           "chosen": {s: (chosen[s]["bbox"] if chosen[s] else None) for s in strategies}})
        y = np.asarray(cache["label"][idx])
        results["directions"][sess] = {
            "frames": len(idx),
            "centre50": metrics(y, centre_pred),
            "strategies": {s: metrics(y, np.asarray(per_strategy[s])) for s in strategies},
            "frame_details": frames,
        }
        print(sess, {s: round(results["directions"][sess]["strategies"][s]["macro_f1"], 4)
                     for s in strategies},
              "centre50", round(results["directions"][sess]["centre50"]["macro_f1"], 4), flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps({s: {"centre50": v["centre50"]["macro_f1"],
                          **{k: x["macro_f1"] for k, x in v["strategies"].items()}}
                      for s, v in results["directions"].items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
