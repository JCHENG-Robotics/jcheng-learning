#!/usr/bin/env python3
"""HXE-E14: SAM3 bottle crop -> DINOv2 ViT-S reference matching.

Compares the SAM3 `bottle` crop against the centre50 crop, using the operator's
product reference images as the gallery. No Qwen verification in this pass.
"""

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
    x1 -= bw * pad; x2 += bw * pad
    y1 -= bh * pad; y2 += bh * pad
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(w, int(round(x2))), min(h, int(round(y2)))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    return rgb[y1:y2, x1:x2]


def class_from_folder(name: str):
    n = name.lower().replace("_", " ").replace("-", " ")
    if "be wtr" in n or "water" in n:
        return 0
    if "coca" in n or "coke" in n:
        return 1
    if "sprite" in n:
        return 2
    return None


def load_refs(root: Path, max_side: int = 1280):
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


def sam3_bbox(rgb, url, min_score):
    body = json.dumps({"image_b64": b64_png(rgb), "sam_prompt": "bottle",
                       "judge_query": "bottle"}).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        res = json.load(r)
    bbox, score = res.get("bbox"), float(res.get("score") or 0)
    if not bbox or score < min_score:
        return None, score
    return bbox, score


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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-0826", required=True, type=Path)
    ap.add_argument("--cache-0902", required=True, type=Path)
    ap.add_argument("--ref-dir", required=True, type=Path)
    ap.add_argument("--url", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--per-class", type=int, default=20)
    ap.add_argument("--sam-min-score", type=float, default=0.5)
    ap.add_argument("--ref-crop", type=float, default=0.8)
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
    ref_bottle, ref_centre, ref_labels, ref_meta = [], [], [], []
    for cls, rgb, name, folder in refs:
        bbox, score = sam3_bbox(rgb, args.url, args.sam_min_score)
        crop = crop_box(rgb, bbox) if bbox else None
        used = "sam3" if crop is not None else "centre"
        ref_bottle.append(crop if crop is not None else centre_frac(rgb, args.ref_crop))
        ref_centre.append(centre_frac(rgb, args.ref_crop))
        ref_labels.append(cls)
        ref_meta.append({"folder": folder, "file": name, "sam_score": score,
                         "bbox": bbox, "crop": used})
    ref_labels = np.asarray(ref_labels)
    fb = embed(ref_bottle)
    fc = embed(ref_centre)

    results = {"per_class": args.per_class, "sam_min_score": args.sam_min_score,
               "reference": ref_meta, "directions": {}}
    z = {"0826": np.load(args.cache_0826), "0902": np.load(args.cache_0902)}

    def run(name, z, indices, ref_feats, mode):
        crops, meta = [], []
        for i in indices:
            rgb = z["wrist"][i]
            if mode == "bottle":
                bbox, score = sam3_bbox(rgb, args.url, args.sam_min_score)
                crop = crop_box(rgb, bbox) if bbox else None
                used = "sam3" if crop is not None else "centre50"
                crops.append(crop if crop is not None else centre50(rgb))
            else:
                bbox, score, used = None, None, "centre50"
                crops.append(centre50(rgb))
            meta.append({"episode": int(z["episode"][i]), "frame": int(z["frame"][i]),
                         "sam_score": score, "bbox": bbox, "crop": used})
        feats = embed(crops)
        sims = feats @ ref_feats.T
        scores = np.full((len(indices), 3), -1.0, dtype=np.float32)
        for c in range(3):
            cols = np.where(ref_labels == c)[0]
            if len(cols):
                scores[:, c] = sims[:, cols].max(axis=1)
        pred_max = scores.argmax(axis=1)
        proto = np.stack([F.normalize(torch.tensor(ref_feats[ref_labels == c].mean(axis=0)), dim=0).numpy()
                          for c in range(3)])
        pred_proto = (feats @ proto.T).argmax(axis=1)
        y = np.asarray(z["label"][indices])
        results["directions"][name] = {
            "mode": mode, "sam3_used": sum(1 for m in meta if m["crop"] == "sam3"),
            "frames": len(indices),
            "max_similarity": metrics(y, pred_max),
            "prototype": metrics(y, pred_proto),
            "frames_meta": meta,
        }
        print(name, mode, "sam3", results["directions"][name]["sam3_used"], "/", len(indices),
              "max", round(results["directions"][name]["max_similarity"]["macro_f1"], 4),
              "proto", round(results["directions"][name]["prototype"]["macro_f1"], 4), flush=True)

    for sess, cache in z.items():
        idx = sample_frames(cache, args.per_class)
        run(f"{sess}_bottle", cache, idx, fb, "bottle")
        run(f"{sess}_centre", cache, idx, fc, "centre")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps({k: {"max": v["max_similarity"]["macro_f1"],
                          "prototype": v["prototype"]["macro_f1"],
                          "sam3_used": v["sam3_used"], "frames": v["frames"]}
                      for k, v in results["directions"].items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
