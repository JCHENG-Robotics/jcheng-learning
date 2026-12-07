#!/usr/bin/env python3
"""Probe the Orin SAM3 + Qwen advisor on JCR_MMR_002 wrist frames.

Sends a small set of BE WTR / Coca-Cola / Sprite frames through the existing
advisory HTTP service (via a laptop SSH tunnel) and saves scores, boxes, masks
and Qwen judgments. No robot, DDS or device access.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

CLASSES = ["BE WTR", "Coca-Cola", "Sprite"]


def b64_png(rgb: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def decode_mask(rle_b64: str, shape) -> np.ndarray:
    raw = base64.b64decode(rle_b64)
    bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8))
    return bits[: shape[0] * shape[1]].reshape(shape).astype(bool)


def pick_frames(z, cls, n_episodes=2, ep=None):
    mask = z["label"] == cls
    if ep is not None:
        mask &= z["episode"] == ep
    eps = sorted(set(int(e) for e in z["episode"][mask]))
    out = []
    for e in eps[:n_episodes]:
        idx = np.where(mask & (z["episode"] == e))[0]
        out.append(int(idx[-1]))  # last frame = 90% of the episode
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-0818", required=True, type=Path)
    ap.add_argument("--cache-0826", required=True, type=Path)
    ap.add_argument("--cache-0902", required=True, type=Path)
    ap.add_argument("--url", default="http://127.0.0.1:18090/infer")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--overlays", required=True, type=Path)
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.overlays.mkdir(parents=True, exist_ok=True)

    z = {"0818": np.load(args.cache_0818), "0826": np.load(args.cache_0826),
         "0902": np.load(args.cache_0902)}
    cases = []
    prompts = {
        0: ["water bottle", "clear plastic bottle"],
        1: ["Coca-Cola bottle"],
        2: ["Sprite bottle"],
    }
    for session in ("0826", "0902"):
        for cls in (0, 1, 2):
            for i in pick_frames(z[session], cls):
                for prompt in prompts[cls]:
                    cases.append((session, cls, i, prompt))
    for i in pick_frames(z["0818"], 1, n_episodes=1, ep=2):
        cases.append(("0818", 1, i, "Coca-Cola bottle"))

    results = []
    for session, cls, i, prompt in cases:
        rgb = z[session]["wrist"][i]
        body = json.dumps({"image_b64": b64_png(rgb), "prompt": prompt}).encode()
        req = urllib.request.Request(args.url, data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            res = json.load(r)
        name = f"{session}_ep{int(z[session]['episode'][i]):03d}_cls{cls}_{prompt.replace(' ', '_')}"
        overlay = None
        if res.get("mask_rle") and res.get("bbox"):
            mask = decode_mask(res["mask_rle"], rgb.shape[:2])
            arr = (rgb.astype(np.float32) * 0.35).astype(np.uint8)
            arr[mask] = rgb[mask]
            im = Image.fromarray(arr)
            d = ImageDraw.Draw(im)
            d.rectangle(res["bbox"], outline=(255, 0, 0), width=2)
            overlay = args.overlays / f"{name}.png"
            im.save(overlay)
        item = {
            "session": session, "episode": int(z[session]["episode"][i]),
            "frame": int(z[session]["frame"][i]), "label": int(z[session]["label"][i]),
            "prompt": prompt, "overlay": str(overlay) if overlay else None,
            "score": res.get("score"), "gate": res.get("gate"),
            "bbox": res.get("bbox"), "judge": res.get("judge"),
            "timings": res.get("timings"),
        }
        results.append(item)
        print(f"{session} ep{int(z[session]['episode'][i]):03d} cls{cls} {prompt!r} "
              f"score={res.get('score')} gate={res.get('gate')} "
              f"judge={res.get('judge')} bbox={res.get('bbox')}", flush=True)
    args.out.write_text(json.dumps({"url": args.url, "results": results}, indent=2) + "\n")
    print("saved", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
