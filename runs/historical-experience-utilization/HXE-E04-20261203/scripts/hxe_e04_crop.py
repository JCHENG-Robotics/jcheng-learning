#!/usr/bin/env python3
"""HXE-E04-C: label-free object crops for the active wrist view.

Two caches:
  - colour: largest green/red blob (Sprite/Coke packaging) with a centre-crop
    fallback; no episode label is used.
  - centre: fixed central 70% crop.

The colour crop is a detector, not a target selector: if a foreground Sprite
occludes the Coca-Cola target, the largest blob is the Sprite and the episode
remains an honest error (the visibility gate should flag it).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def masks(rgb: np.ndarray):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    green = ((h >= 35) & (h <= 85) & (s >= 80) & (v >= 40))
    red = (((h <= 10) | (h >= 170)) & (s >= 100) & (v >= 40))
    return (green | red).astype(np.uint8)


def largest_box(mask: np.ndarray):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return None
    areas = stats[1:, cv2.CC_STAT_AREA]
    i = int(np.argmax(areas)) + 1
    if stats[i, cv2.CC_STAT_AREA] < 0.005 * mask.size:
        return None
    x, y, w, h = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP], stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
    return x, y, w, h


def centre_crop(rgb: np.ndarray, frac: float = 0.70) -> np.ndarray:
    h, w = rgb.shape[:2]
    bw, bh = int(w * frac), int(h * frac)
    x0, y0 = (w - bw) // 2, (h - bh) // 2
    return rgb[y0:y0 + bh, x0:x0 + bw]


def square_crop(rgb: np.ndarray, box, pad: float = 1.3):
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    side = max(w, h) * pad
    x0, y0 = int(cx - side / 2), int(cy - side / 2)
    x1, y1 = int(cx + side / 2), int(cy + side / 2)
    h_img, w_img = rgb.shape[:2]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w_img, x1), min(h_img, y1)
    return rgb[y0:y1, x0:x1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-0818", required=True, type=Path)
    ap.add_argument("--cache-0826", required=True, type=Path)
    ap.add_argument("--cache-0902", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--size", type=int, default=224)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    caches = {"0818": args.cache_0818, "0826": args.cache_0826, "0902": args.cache_0902}
    for session, path in caches.items():
        z = np.load(path)
        colour, centre, ok, area, source = [], [], [], [], []
        for i, rgb in enumerate(z["wrist"]):
            m = masks(rgb)
            box = largest_box(m)
            if box is not None:
                crop = square_crop(rgb, box)
                source.append("colour")
                ok.append(True)
                area.append(float(box[2] * box[3] / rgb.shape[0] / rgb.shape[1]))
            else:
                crop = centre_crop(rgb)
                source.append("centre_fallback")
                ok.append(False)
                area.append(0.0)
            colour.append(np.asarray(Image.fromarray(crop).resize((args.size, args.size), Image.BILINEAR)))
            centre.append(np.asarray(Image.fromarray(centre_crop(rgb)).resize((args.size, args.size), Image.BILINEAR)))
            if (i + 1) % 200 == 0:
                print(session, i + 1, len(z["wrist"]), flush=True)
        np.savez(args.out / f"{session}.npz",
                 wrist_colour=np.stack(colour), wrist_centre=np.stack(centre),
                 label=z["label"], episode=z["episode"], frame=z["frame"],
                 crop_ok=np.array(ok), crop_area=np.array(area, dtype=np.float32),
                 crop_source=np.array(source))
        meta = {
            "session": session, "samples": int(len(colour)),
            "colour_crop_rate": float(np.mean(ok)),
            "centre_fallback_rate": float(1 - np.mean(ok)),
            "mean_crop_area": float(np.mean(area)),
        }
        (args.out / f"{session}.json").write_text(json.dumps(meta, indent=2) + "\n")
        print("saved", session, meta, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
