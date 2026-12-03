#!/usr/bin/env python3
"""Train the pseudo-labelled 3-class SKU detectors (forward and reverse)."""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector-root", required=True, type=Path)
    ap.add_argument("--runs", required=True, type=Path)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--device", default="0")
    ap.add_argument("--only", choices=["forward", "reverse", "both"], default="both")
    ap.add_argument("--base-model", default="yolov8n.pt")
    args = ap.parse_args()
    names = ("forward", "reverse") if args.only == "both" else (args.only,)
    for name in names:
        model = YOLO(args.base_model)
        result = model.train(
            data=str(args.detector_root / name / "data.yaml"),
            epochs=args.epochs, imgsz=224, batch=32, device=args.device,
            workers=2, project=str(args.runs), name=name, exist_ok=True,
            plots=False, patience=10, verbose=True,
        )
        print(name, "best", result.save_dir, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
