#!/usr/bin/env python3
"""HXE-E04: target-visibility audit of the active wrist view.

Colour is a cheap, independent proxy for the visible product: Sprite is green,
Coca-Cola is red, BE WTR is clear (not colour-audited). For each episode we
measure how often the target colour is present and how often the other colour
dominates in the 50-90% wrist frames.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

CLASSES = ["BE WTR", "Coca-Cola", "Sprite"]
GREEN = "green"
RED = "red"


def masks(rgb: np.ndarray):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    green = ((h >= 35) & (h <= 85) & (s >= 80) & (v >= 40))
    red = (((h <= 10) | (h >= 170)) & (s >= 100) & (v >= 40))
    return green, red


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-0818", required=True, type=Path)
    ap.add_argument("--cache-0826", required=True, type=Path)
    ap.add_argument("--cache-0902", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--visible-threshold", type=float, default=0.01)
    ap.add_argument("--strong-threshold", type=float, default=0.03)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    caches = {"0818": args.cache_0818, "0826": args.cache_0826, "0902": args.cache_0902}
    rows = []
    for session, path in caches.items():
        z = np.load(path)
        wrist, labels, eps = z["wrist"], z["label"], z["episode"]
        for ep in sorted(set(int(e) for e in eps)):
            idx = np.where(eps == ep)[0]
            cls = int(labels[idx[0]])
            if cls == 0:
                rows.append({"session": session, "episode": ep, "class": "BE WTR",
                             "colour_audited": False, "frames": int(len(idx))})
                continue
            target = GREEN if cls == 2 else RED
            other = RED if cls == 2 else GREEN
            tr, orr, vis, strong, wrong = [], [], [], [], []
            for i in idx:
                g, r = masks(wrist[i])
                g_ratio = float(g.mean())
                r_ratio = float(r.mean())
                target_ratio = g_ratio if target == GREEN else r_ratio
                other_ratio = r_ratio if target == GREEN else g_ratio
                tr.append(target_ratio)
                orr.append(other_ratio)
                vis.append(target_ratio >= args.visible_threshold)
                strong.append(target_ratio >= args.strong_threshold)
                wrong.append(other_ratio >= args.strong_threshold and other_ratio > target_ratio * 1.5)
            rows.append({
                "session": session, "episode": ep, "class": CLASSES[cls],
                "colour_audited": True, "frames": int(len(idx)),
                "target_colour": target,
                "target_ratio_mean": float(np.mean(tr)),
                "other_ratio_mean": float(np.mean(orr)),
                "visible_frac": float(np.mean(vis)),
                "strong_frac": float(np.mean(strong)),
                "wrong_dominant_frac": float(np.mean(wrong)),
                "flagged": bool(np.mean(vis) < 0.5 or np.mean(wrong) > 0.3),
            })
        print(session, "done", len(rows), flush=True)

    summary = {}
    for session in caches:
        for cls in ("Coca-Cola", "Sprite"):
            sub = [r for r in rows if r["session"] == session and r["class"] == cls and r["colour_audited"]]
            summary[f"{session}/{cls}"] = {
                "episodes": len(sub),
                "flagged": sum(1 for r in sub if r["flagged"]),
                "mean_visible_frac": float(np.mean([r["visible_frac"] for r in sub])) if sub else None,
                "mean_wrong_dominant_frac": float(np.mean([r["wrong_dominant_frac"] for r in sub])) if sub else None,
            }
    (args.out / "visibility.json").write_text(json.dumps({"summary": summary, "episodes": rows}, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
