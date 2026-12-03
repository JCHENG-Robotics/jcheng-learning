#!/usr/bin/env python3
"""HXE-E17: BE WTR-specific fallback for the E16 unknown frames."""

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
QUERY = ("BE WTR transparent glass bottle with a white BE WTR label "
         "(not a green Sprite and not a red Coca-Cola bottle)")


def b64_png(rgb):
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def ask(url, rgb):
    body = json.dumps({"image_b64": b64_png(rgb),
                       "sam_prompt": "transparent glass bottle",
                       "judge_query": QUERY}).encode()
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
    ap.add_argument("--e16", required=True, type=Path)
    ap.add_argument("--url", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--min-p", type=float, default=0.8)
    args = ap.parse_args()

    e16 = json.loads(args.e16.read_text())
    z = {"0826": np.load(args.cache_0826), "0902": np.load(args.cache_0902)}
    results = {"min_p": args.min_p, "directions": {}}

    for sess, cache in z.items():
        recs = e16["directions"][sess]["records"]
        out = []
        y, base, fallback, accepted = [], [], [], []
        for r in recs:
            ep, fr = int(r["episode"]), int(r["frame"])
            idx = np.where((cache["episode"] == ep) & (cache["frame"] == fr))[0]
            if len(idx) != 1:
                continue
            rgb = cache["wrist"][int(idx[0])]
            label = int(cache["label"][int(idx[0])])
            top1 = int(r["top1"]); top2 = int(r["top2"])
            b = top2 if (not r["ok1"] and r["ok2"]) else top1
            y.append(label); base.append(b)
            if r["unknown"]:
                res = ask(args.url, rgb)
                judge = res.get("judge") or {}
                ok = (res.get("gate") == "JUDGE" and judge.get("answer") == "yes"
                      and float(judge.get("p_yes") or 0) >= args.min_p)
                if ok:
                    fallback.append(0); accepted.append(True)
                else:
                    fallback.append(b); accepted.append(False)
                out.append({"episode": ep, "frame": fr, "label": label,
                            "score": res.get("score"), "gate": res.get("gate"),
                            "bbox": res.get("bbox"), "judge": judge,
                            "accepted_be_wtr": bool(ok)})
            else:
                fallback.append(b); accepted.append(True)
        y = np.asarray(y); base = np.asarray(base); fallback = np.asarray(fallback)
        acc = np.asarray(accepted)
        results["directions"][sess] = {
            "frames": len(y),
            "unknown_frames": len(out),
            "baseline_qwen_top2": metrics(y, base),
            "fallback": metrics(y, fallback),
            "fallback_coverage": float((acc | ~np.asarray([r["unknown"] for r in recs[:len(y)]])).mean()),
            "unknown_details": out,
        }
        # stricter unknown coverage: fallback accepted only where E16 unknown
        print(sess, "unknown", len(out), "accepted_be_wtr", sum(1 for x in out if x["accepted_be_wtr"]),
              "baseline", round(results["directions"][sess]["baseline_qwen_top2"]["macro_f1"], 4),
              "fallback", round(results["directions"][sess]["fallback"]["macro_f1"], 4), flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps({s: {"unknown": v["unknown_frames"],
                          "accepted_be_wtr": sum(1 for x in v["unknown_details"] if x["accepted_be_wtr"]),
                          "baseline": v["baseline_qwen_top2"]["macro_f1"],
                          "fallback": v["fallback"]["macro_f1"]}
                      for s, v in results["directions"].items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
