#!/usr/bin/env python3
"""Run the pseudo-labelled SKU detector on a test session and save detections."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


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
    ap.add_argument("--model", required=True)
    ap.add_argument("--cache", required=True, type=Path)
    ap.add_argument("--mode", required=True, choices=["forward", "reverse"])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--conf", type=float, default=0.05)
    args = ap.parse_args()

    from ultralytics import YOLO

    z = np.load(args.cache)
    mask = balanced_0902(z) if args.mode == "forward" else np.ones(len(z["label"]), dtype=bool)
    idxs = np.where(mask)[0]
    model = YOLO(args.model)
    out = {"mode": args.mode, "model": args.model, "cache": str(args.cache),
           "conf_threshold": args.conf, "frames": []}
    for n, i in enumerate(idxs, 1):
        rgb = z["wrist"][i]
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        res = model.predict(source=bgr, imgsz=224, conf=args.conf, verbose=False)[0]
        dets = []
        for c, cf, b in zip(res.boxes.cls, res.boxes.conf, res.boxes.xyxy):
            dets.append({"class": int(c), "conf": float(cf), "box": [float(x) for x in b]})
        out["frames"].append({
            "index": int(i), "episode": int(z["episode"][i]), "label": int(z["label"][i]),
            "detections": dets,
        })
        if n % 100 == 0:
            print(args.mode, n, len(idxs), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out) + "\n")
    print("saved", args.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
