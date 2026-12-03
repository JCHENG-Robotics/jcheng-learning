#!/usr/bin/env python3
"""HXE-E09: target-aware BE WTR labeling batch via the modified advisor."""

from __future__ import annotations

import argparse
import base64
import io
import json
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

SAM_PROMPT = "transparent glass bottle"
JUDGE_QUERY = (
    "BE WTR transparent glass bottle with a white BE WTR label "
    "(not a green Sprite and not a red Coca-Cola bottle)"
)


def b64_png(rgb: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def decode_mask(rle_b64: str, shape) -> np.ndarray:
    bits = np.unpackbits(np.frombuffer(base64.b64decode(rle_b64), dtype=np.uint8))
    return bits[: shape[0] * shape[1]].reshape(shape).astype(bool)


def sample_episodes(z, per_session: int):
    labels, eps = z["label"], z["episode"]
    episodes = sorted(set(int(e) for e in eps[labels == 0]))
    if len(episodes) > per_session:
        idx = np.linspace(0, len(episodes) - 1, per_session).round().astype(int)
        episodes = [episodes[i] for i in idx]
    out = []
    for e in episodes:
        idx = np.where((eps == e) & (labels == 0))[0]
        out.append(int(idx[-1]))  # last frame = 90% of the episode
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-0826", required=True, type=Path)
    ap.add_argument("--cache-0902", required=True, type=Path)
    ap.add_argument("--url", default="http://127.0.0.1:18091/infer")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--overlays", required=True, type=Path)
    ap.add_argument("--per-session", type=int, default=20)
    ap.add_argument("--sam-prompt", default=SAM_PROMPT)
    ap.add_argument("--judge-query", default=JUDGE_QUERY)
    ap.add_argument("--min-p-yes", type=float, default=0.8)
    ap.add_argument("--max-colour", type=float, default=0.05)
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.overlays.mkdir(parents=True, exist_ok=True)

    z = {"0826": np.load(args.cache_0826), "0902": np.load(args.cache_0902)}
    frames = []
    for session in ("0826", "0902"):
        for i in sample_episodes(z[session], args.per_session):
            frames.append((session, i))

    results = []
    for session, i in frames:
        rgb = z[session]["wrist"][i]
        body = json.dumps({
            "image_b64": b64_png(rgb),
            "sam_prompt": args.sam_prompt,
            "judge_query": args.judge_query,
        }).encode()
        req = urllib.request.Request(args.url, data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            res = json.load(r)
        colours = res.get("mask_colours") or {"green": 0.0, "red": 0.0}
        judge = res.get("judge") or {}
        accepted = (
            res.get("gate") == "JUDGE"
            and str(judge.get("answer", "")).lower() == "yes"
            and float(judge.get("p_yes", 0.0)) >= args.min_p_yes
            and colours.get("green", 1.0) <= args.max_colour
            and colours.get("red", 1.0) <= args.max_colour
        )
        overlay = None
        if res.get("mask_rle") and res.get("bbox"):
            mask = decode_mask(res["mask_rle"], rgb.shape[:2])
            arr = (rgb.astype(np.float32) * 0.35).astype(np.uint8)
            arr[mask] = rgb[mask]
            im = Image.fromarray(arr)
            d = ImageDraw.Draw(im)
            d.rectangle(res["bbox"], outline=(255, 0, 0), width=2)
            name = f"{session}_ep{int(z[session]['episode'][i]):03d}_{'accept' if accepted else 'reject'}.png"
            overlay = args.overlays / name
            im.save(overlay)
        results.append({
            "session": session, "episode": int(z[session]["episode"][i]),
            "frame": int(z[session]["frame"][i]),
            "score": res.get("score"), "gate": res.get("gate"),
            "bbox": res.get("bbox"), "area": res.get("area"),
            "mask_colours": colours, "judge": res.get("judge"),
            "accepted": bool(accepted),
            "overlay": "overlays/" + Path(overlay).name if overlay else None,
            "timings": res.get("timings"),
        })
        print(f"{session} ep{int(z[session]['episode'][i]):03d} score={res.get('score')} "
              f"gate={res.get('gate')} judge={judge.get('answer')} p={judge.get('p_yes')} "
              f"colours={colours} accepted={accepted}", flush=True)

    total = len(results)
    accepted = sum(1 for r in results if r["accepted"])
    summary = {
        "sam_prompt": args.sam_prompt,
        "judge_query": args.judge_query,
        "total": total,
        "accepted": accepted,
        "coverage": accepted / max(total, 1),
        "gates": {g: sum(1 for r in results if r["gate"] == g) for g in ("JUDGE", "SKIP", "NO_MASK")},
        "judge_yes": sum(1 for r in results if (r["judge"] or {}).get("answer") == "yes"),
        "judge_no": sum(1 for r in results if (r["judge"] or {}).get("answer") == "no"),
        "colour_rejected": sum(
            1 for r in results
            if (r["mask_colours"].get("green", 1.0) > args.max_colour
                or r["mask_colours"].get("red", 1.0) > args.max_colour)
        ),
    }
    args.out.write_text(json.dumps({"summary": summary, "results": results}, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
