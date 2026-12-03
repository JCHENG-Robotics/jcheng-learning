#!/usr/bin/env python3
"""HXE-E13: reference-image product matching with DINOv2.

Mock gallery from K27: a few centre50 crops per class from one session, test on
the other session. When the operator sends product reference images, the same
script can take a directory instead (not implemented yet).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

CLASSES = ["BE WTR", "Coca-Cola", "Sprite"]


def centre50(rgb):
    h, w = rgb.shape[:2]
    x0, x1 = int(0.25 * w), int(0.75 * w)
    y0, y1 = int(0.25 * h), int(0.75 * h)
    return rgb[y0:y1, x0:x1]


def split_0826(z):
    labels, eps = z["label"], z["episode"]
    train, test = [], []
    for cls in range(3):
        e = sorted(set(int(x) for x in eps[labels == cls]))
        test += e[::4]
        train += [x for x in e if x not in set(e[::4])]
    return np.isin(eps, train), np.isin(eps, test)


def balanced_0902(z, per_class=42):
    labels, eps = z["label"], z["episode"]
    keep = []
    for cls in range(3):
        e = sorted(set(int(x) for x in eps[labels == cls]))
        if len(e) > per_class:
            idx = np.linspace(0, len(e) - 1, per_class).round().astype(int)
            e = [e[i] for i in idx]
        keep += e
    return np.isin(eps, keep)


def gallery_indices(z, mask, n_ref):
    """Last frame of the first n_ref episodes per class within mask."""
    labels, eps = z["label"], z["episode"]
    out = []
    for cls in range(3):
        e = sorted(set(int(x) for x in eps[mask & (labels == cls)]))[:n_ref]
        for ep in e:
            idx = np.where(mask & (eps == ep) & (labels == cls))[0]
            out.append(int(idx[-1]))
    return out


def metrics(y_true, y_pred):
    import numpy as np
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
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--n-ref", type=int, default=5)
    args = ap.parse_args()

    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14",
                           trust_repo=True, verbose=False)
    model.eval()
    if torch.cuda.is_available():
        model.cuda()
    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])

    @torch.no_grad()
    def embed(rgbs, batch=32):
        out = []
        for i in range(0, len(rgbs), batch):
            xs = torch.stack([tf(Image.fromarray(centre50(r))) for r in rgbs[i:i + batch]])
            if torch.cuda.is_available():
                xs = xs.cuda()
            feats = model(xs)
            out.append(F.normalize(feats, dim=1).cpu())
        return torch.cat(out, dim=0).numpy()

    z82, z90 = np.load(args.cache_0826), np.load(args.cache_0902)
    tr82, _ = split_0826(z82)
    ref82 = gallery_indices(z82, tr82, args.n_ref)
    ref90 = gallery_indices(z90, np.ones(len(z90["label"]), dtype=bool), args.n_ref)

    results = {"n_ref": args.n_ref, "directions": {}}

    def run(name, ref_z, ref_idx, test_z, test_mask):
        ref_feats = embed(ref_z["wrist"][ref_idx])
        ref_labels = np.asarray(ref_z["label"][ref_idx])
        test_idx = np.where(test_mask)[0]
        test_feats = embed(test_z["wrist"][test_idx])
        sims = test_feats @ ref_feats.T  # [N, R]
        # max similarity per class
        scores = np.full((len(test_idx), 3), -1.0, dtype=np.float32)
        for c in range(3):
            cols = np.where(ref_labels == c)[0]
            if len(cols):
                scores[:, c] = sims[:, cols].max(axis=1)
        pred = scores.argmax(axis=1)
        # prototype: class mean of gallery features
        proto = np.stack([F.normalize(torch.tensor(ref_feats[ref_labels == c].mean(axis=0)), dim=0).numpy()
                          for c in range(3)])
        pred_proto = (test_feats @ proto.T).argmax(axis=1)
        y = np.asarray(test_z["label"][test_idx])
        results["directions"][name] = {
            "gallery": {"images": len(ref_idx),
                        "per_class": {CLASSES[c]: int((ref_labels == c).sum()) for c in range(3)}},
            "max_similarity": metrics(y, pred),
            "prototype": metrics(y, pred_proto),
        }
        print(name, "max", round(results["directions"][name]["max_similarity"]["macro_f1"], 4),
              "proto", round(results["directions"][name]["prototype"]["macro_f1"], 4), flush=True)

    run("0826_gallery -> 0902_test", z82, ref82, z90, balanced_0902(z90))
    run("0902_gallery -> 0826_test", z90, ref90, z82, np.ones(len(z82["label"]), dtype=bool))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps({k: {"max": v["max_similarity"]["macro_f1"],
                          "prototype": v["prototype"]["macro_f1"]}
                      for k, v in results["directions"].items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
