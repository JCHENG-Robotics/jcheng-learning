#!/usr/bin/env python3
"""Evaluate pseudo-labelled SKU detector detections as identity predictions."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

CLASSES = ["BE WTR", "Coca-Cola", "Sprite"]


def metrics(y_true, y_pred, labels=(0, 1, 2)):
    cm = confusion_matrix(y_true, y_pred, labels=list(labels))
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=list(labels), zero_division=0)),
        "accuracy": float((np.asarray(y_true) == np.asarray(y_pred)).mean()),
        "per_class_recall": {
            CLASSES[i]: float(cm[j, j] / cm[j].sum()) if cm[j].sum() else 0.0
            for j, i in enumerate(labels)
        },
        "confusion_matrix": cm.tolist(),
        "n": int(len(y_true)),
    }


def eval_mode(path: Path):
    data = json.loads(path.read_text())
    frames = data["frames"]
    frame_true, frame_pred = [], []
    ep_frames = {}
    covered = 0
    for f in frames:
        dets = f["detections"]
        ep = f["episode"]
        ep_frames.setdefault(ep, {"label": f["label"], "scores": np.zeros(3), "any": False})
        if not dets:
            continue
        covered += 1
        best = max(dets, key=lambda d: d["conf"])
        frame_true.append(f["label"])
        frame_pred.append(best["class"])
        for d in dets:
            ep_frames[ep]["scores"][d["class"]] += d["conf"]
            ep_frames[ep]["any"] = True
    ep_true, ep_pred, ep_covered = [], [], 0
    for ep, info in sorted(ep_frames.items()):
        if not info["any"]:
            continue
        ep_covered += 1
        ep_true.append(info["label"])
        ep_pred.append(int(np.argmax(info["scores"])))
    return {
        "frames": len(frames),
        "frame_coverage": covered / max(len(frames), 1),
        "frame_level": metrics(frame_true, frame_pred),
        "episodes": len(ep_frames),
        "episode_coverage": ep_covered / max(len(ep_frames), 1),
        "episode_level": metrics(ep_true, ep_pred),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--forward", required=True, type=Path)
    ap.add_argument("--reverse", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    results = {"protocol": "HXE-E07", "forward": eval_mode(args.forward),
               "reverse": eval_mode(args.reverse)}
    results["verdict"] = {
        "forward_frame_macro_f1": results["forward"]["frame_level"]["macro_f1"],
        "forward_episode_macro_f1": results["forward"]["episode_level"]["macro_f1"],
        "reverse_frame_macro_f1": results["reverse"]["frame_level"]["macro_f1"],
        "reverse_episode_macro_f1": results["reverse"]["episode_level"]["macro_f1"],
        "centre50_forward_reference": 0.8903,
        "centre50_reverse_reference": 0.9841,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results["verdict"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
