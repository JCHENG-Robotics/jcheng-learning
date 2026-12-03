#!/usr/bin/env python3
"""Build pseudo-labelled YOLO detection datasets for the 3 SKUs.

Pseudo-boxes:
  - BE WTR: central box (0.25, 0.25, 0.75, 0.75)
  - Coca-Cola: largest red connected component, expanded 1.3x
  - Sprite: largest green connected component, expanded 1.3x
  - fallback: central box

This is a task-specific detector dataset built without manual boxes; it is a
pseudo-label experiment, not a measured detector benchmark.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

CLASSES = ["BE WTR", "Coca-Cola", "Sprite"]


def masks(rgb: np.ndarray):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    green = ((h >= 35) & (h <= 85) & (s >= 80) & (v >= 40))
    red = (((h <= 10) | (h >= 170)) & (s >= 100) & (v >= 40))
    return green.astype(np.uint8), red.astype(np.uint8)


def largest_box(mask: np.ndarray):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return None
    i = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
    if stats[i, cv2.CC_STAT_AREA] < 0.005 * mask.size:
        return None
    return (int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP]),
            int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT]))


def central_box(h: int, w: int):
    return int(0.25 * w), int(0.25 * h), int(0.50 * w), int(0.50 * h)


def expand_box(box, h: int, w: int, pad: float = 1.3):
    x, y, bw, bh = box
    cx, cy = x + bw / 2, y + bh / 2
    side = max(bw, bh) * pad
    x0, y0 = int(cx - side / 2), int(cy - side / 2)
    x1, y1 = int(cx + side / 2), int(cy + side / 2)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    return x0, y0, max(1, x1 - x0), max(1, y1 - y0)


def write_sample(rgb: np.ndarray, cls: int, split_dir: Path, stem: str):
    h, w = rgb.shape[:2]
    if cls == 0:
        box = central_box(h, w)
    else:
        g, r = masks(rgb)
        box = largest_box(r if cls == 1 else g)
        if box is None:
            box = central_box(h, w)
        else:
            box = expand_box(box, h, w)
    x, y, bw, bh = box
    cx, cy = (x + bw / 2) / w, (y + bh / 2) / h
    nw, nh = bw / w, bh / h
    (split_dir / "images").mkdir(parents=True, exist_ok=True)
    (split_dir / "labels").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(split_dir / "images" / f"{stem}.jpg"),
                cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 95])
    (split_dir / "labels" / f"{stem}.txt").write_text(f"{cls} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n")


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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-0826", required=True, type=Path)
    ap.add_argument("--cache-0902", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--only", choices=["forward", "reverse", "both"], default="both")
    args = ap.parse_args()

    z82, z90 = np.load(args.cache_0826), np.load(args.cache_0902)
    tr82, te82 = split_0826(z82)

    # forward: train 0826 train, val 0826 holdout, test 0902 balanced
    fwd = args.out / "forward"
    if args.only in ("forward", "both"):
        for mask, split in ((tr82, "train"), (te82, "val")):
            for i in np.where(mask)[0]:
                write_sample(z82["wrist"][i], int(z82["label"][i]),
                             fwd / split, f"0826_{int(z82['episode'][i]):03d}_{int(z82['frame'][i]):03d}")

    # reverse: train 0902 with 10 episodes/class held out for validation;
    # test 0826 all is used by the evaluator, never by training.
    rev = args.out / "reverse"
    if args.only in ("reverse", "both"):
        def split_0902_detector(z, val_per_class=10):
            labels, eps = z["label"], z["episode"]
            train, val = [], []
            for cls in range(3):
                e = sorted(set(int(x) for x in eps[labels == cls]))
                stride = max(1, len(e) // val_per_class)
                v = e[::stride][:val_per_class]
                val += v
                train += [x for x in e if x not in set(v)]
            return np.isin(eps, train), np.isin(eps, val)

        tr90, va90 = split_0902_detector(z90)
        for mask, split in ((tr90, "train"), (va90, "val")):
            for i in np.where(mask)[0]:
                write_sample(z90["wrist"][i], int(z90["label"][i]),
                             rev / split, f"0902_{int(z90['episode'][i]):03d}_{int(z90['frame'][i]):03d}")

    for name in ("forward", "reverse"):
        (args.out / name / "data.yaml").write_text(
            f"path: {args.out / name}\ntrain: train/images\nval: val/images\n"
            f"names:\n  0: BE WTR\n  1: Coca-Cola\n  2: Sprite\n"
        )
        counts = {s: len(list((args.out / name / s / 'images').glob('*.jpg')))
                  for s in ('train', 'val')}
        print(name, counts, flush=True)
    (args.out / "manifest.json").write_text(json.dumps({
        "forward": {"train": "0826 E02 train", "val": "0826 E02 holdout", "test": "0902 balanced"},
        "reverse": {"train": "0902 not in balanced test", "val": "0902 balanced", "test": "0826 all"},
    }, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
