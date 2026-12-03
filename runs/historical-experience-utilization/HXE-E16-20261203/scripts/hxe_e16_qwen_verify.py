#!/usr/bin/env python3
"""HXE-E16: Qwen verification of the centre-IoU selected bottle crop.

Consumes the E15 top-K result (no SAM3 rerun): for each frame, pick the
centre-IoU candidate, ask Qwen whether it is the DINO top-1 product; if no,
try the DINO top-2 product; otherwise keep top-1 or mark unknown.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score

CLASSES = ["BE WTR", "Coca-Cola", "Sprite"]
QUERIES = [
    "BE WTR transparent glass bottle with a white BE WTR label",
    "Coca-Cola bottle with a red Coca-Cola label",
    "Sprite bottle with a green Sprite label",
]


def b64_png(rgb):
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def ask(url, rgb, bbox, query):
    body = json.dumps({"image_b64": b64_png(rgb), "bbox": bbox, "query": query}).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


def metrics(y_true, y_pred):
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
    ap.add_argument("--e15", required=True, type=Path)
    ap.add_argument("--url", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--min-p", type=float, default=0.8)
    args = ap.parse_args()

    e15 = json.loads(args.e15.read_text())
    z = {"0826": np.load(args.cache_0826), "0902": np.load(args.cache_0902)}
    results = {"min_p": args.min_p, "directions": {}}

    for sess, cache in z.items():
        base = e15["directions"][sess]
        base_pred = []
        q1_pred, q2_pred, unknown = [], [], []
        records = []
        for fd in base["frame_details"]:
            ep, fr = int(fd["episode"]), int(fd["frame"])
            idx = np.where((cache["episode"] == ep) & (cache["frame"] == fr))[0]
            if len(idx) != 1:
                continue
            rgb = cache["wrist"][int(idx[0])]
            cands = fd["candidates"]
            if not cands:
                continue
            chosen = max(cands, key=lambda c: c["iou"])
            scores = chosen["scores"]
            order = list(np.argsort(scores)[::-1])
            top1, top2 = int(order[0]), int(order[1])
            bbox = chosen["bbox"]
            a1 = ask(args.url, rgb, bbox, QUERIES[top1])
            ok1 = a1.get("answer") == "yes" and float(a1.get("p_yes") or 0) >= args.min_p
            a2 = None
            ok2 = False
            if not ok1:
                a2 = ask(args.url, rgb, bbox, QUERIES[top2])
                ok2 = a2.get("answer") == "yes" and float(a2.get("p_yes") or 0) >= args.min_p
            base_pred.append(chosen["pred"])
            q1_pred.append(top1)
            if ok1:
                q2_pred.append(top1); unknown.append(False)
            elif ok2:
                q2_pred.append(top2); unknown.append(False)
            else:
                q2_pred.append(top1); unknown.append(True)
            records.append({"episode": ep, "frame": fr, "label": int(cache["label"][int(idx[0])]),
                            "candidate": chosen, "top1": top1, "top2": top2,
                            "qwen1": a1, "qwen2": a2, "ok1": ok1, "ok2": ok2,
                            "unknown": not (ok1 or ok2)})
        y = np.asarray([r["label"] for r in records])
        base_pred = np.asarray([r["candidate"]["pred"] for r in records])
        q1_pred = np.asarray([r["top1"] for r in records])
        q2_pred = np.asarray([r["top2"] if (not r["ok1"] and r["ok2"]) else r["top1"] for r in records])
        known = np.asarray([not r["unknown"] for r in records])
        results["directions"][sess] = {
            "frames": len(records),
            "baseline_centre_iou": metrics(y, base_pred),
            "qwen_top1": metrics(y, q1_pred),
            "qwen_top2": metrics(y, q2_pred),
            "qwen_unknown": {
                "coverage": float(known.mean()) if len(known) else 0.0,
                "accepted_accuracy": float((q2_pred[known] == y[known]).mean()) if known.any() else 0.0,
                "known_metrics": metrics(y[known], q2_pred[known]) if known.any() else None,
            },
            "records": records,
        }
        print(sess, "baseline", round(results["directions"][sess]["baseline_centre_iou"]["macro_f1"], 4),
              "qwen_top2", round(results["directions"][sess]["qwen_top2"]["macro_f1"], 4),
              "coverage", round(results["directions"][sess]["qwen_unknown"]["coverage"], 3),
              "accepted_acc", round(results["directions"][sess]["qwen_unknown"]["accepted_accuracy"], 4),
              flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps({s: {"baseline": v["baseline_centre_iou"]["macro_f1"],
                          "qwen_top2": v["qwen_top2"]["macro_f1"],
                          "coverage": v["qwen_unknown"]["coverage"],
                          "accepted_accuracy": v["qwen_unknown"]["accepted_accuracy"]}
                      for s, v in results["directions"].items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
