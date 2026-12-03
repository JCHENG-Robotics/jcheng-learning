#!/usr/bin/env python3
"""HXE-E10: BE WTR batch with gate 0.7 and a clear-glass fallback prompt."""

from __future__ import annotations

import argparse
import base64
import io
import json
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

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
    return [int(np.where((eps == e) & (labels == 0))[0][-1]) for e in episodes]


def request(url, image_b64, sam_prompt, judge_query):
    body = json.dumps({"image_b64": image_b64, "sam_prompt": sam_prompt,
                       "judge_query": judge_query}).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-0826", required=True, type=Path)
    ap.add_argument("--cache-0902", required=True, type=Path)
    ap.add_argument("--url", default="http://127.0.0.1:18091/infer")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--overlays", required=True, type=Path)
    ap.add_argument("--per-session", type=int, default=30)
    ap.add_argument("--sam-prompts", default="transparent glass bottle,clear glass bottle")
    ap.add_argument("--judge-query", default=JUDGE_QUERY)
    ap.add_argument("--min-p-yes", type=float, default=0.8)
    ap.add_argument("--max-colour", type=float, default=0.05)
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.overlays.mkdir(parents=True, exist_ok=True)
    prompts = [p.strip() for p in args.sam_prompts.split(",") if p.strip()]

    z = {"0826": np.load(args.cache_0826), "0902": np.load(args.cache_0902)}
    frames = [(s, i) for s in ("0826", "0902") for i in sample_episodes(z[s], args.per_session)]

    results = []
    for session, i in frames:
        rgb = z[session]["wrist"][i]
        image_b64 = b64_png(rgb)
        attempts = []
        chosen = None
        for prompt in prompts:
            res = request(args.url, image_b64, prompt, args.judge_query)
            colours = res.get("mask_colours") or {"green": 0.0, "red": 0.0}
            judge = res.get("judge") or {}
            accepted = (
                res.get("gate") == "JUDGE"
                and str(judge.get("answer", "")).lower() == "yes"
                and float(judge.get("p_yes", 0.0)) >= args.min_p_yes
                and colours.get("green", 1.0) <= args.max_colour
                and colours.get("red", 1.0) <= args.max_colour
            )
            item = {"prompt": prompt, "score": res.get("score"), "gate": res.get("gate"),
                    "bbox": res.get("bbox"), "area": res.get("area"),
                    "mask_colours": colours, "judge": res.get("judge"),
                    "accepted": bool(accepted), "timings": res.get("timings"),
                    "mask_rle": res.get("mask_rle")}
            attempts.append(item)
            if chosen is None or (item["accepted"] and not chosen["accepted"]):
                chosen = item
            if item["accepted"]:
                break

        overlay = None
        if chosen and chosen.get("mask_rle") and chosen.get("bbox"):
            mask = decode_mask(chosen["mask_rle"], rgb.shape[:2])
            arr = (rgb.astype(np.float32) * 0.35).astype(np.uint8)
            arr[mask] = rgb[mask]
            im = Image.fromarray(arr)
            d = ImageDraw.Draw(im)
            d.rectangle(chosen["bbox"], outline=(255, 0, 0), width=2)
            name = f"{session}_ep{int(z[session]['episode'][i]):03d}_{'accept' if chosen['accepted'] else 'reject'}.png"
            overlay = args.overlays / name
            im.save(overlay)
        results.append({
            "session": session, "episode": int(z[session]["episode"][i]),
            "frame": int(z[session]["frame"][i]),
            "accepted": bool(chosen and chosen["accepted"]),
            "chosen_prompt": chosen["prompt"] if chosen else None,
            "score": chosen["score"] if chosen else None,
            "judge": chosen["judge"] if chosen else None,
            "mask_colours": chosen["mask_colours"] if chosen else None,
            "bbox": chosen["bbox"] if chosen else None,
            "attempts": [{k: v for k, v in a.items() if k != "mask_rle"} for a in attempts],
            "overlay": "overlays/" + Path(overlay).name if overlay else None,
        })
        print(f"{session} ep{int(z[session]['episode'][i]):03d} accepted={results[-1]['accepted']} "
              f"prompt={results[-1]['chosen_prompt']!r} score={results[-1]['score']} "
              f"judge={(results[-1]['judge'] or {}).get('answer')} "
              f"p={(results[-1]['judge'] or {}).get('p_yes')} attempts={len(attempts)}", flush=True)

    total = len(results)
    accepted = sum(1 for r in results if r["accepted"])
    by_prompt = {}
    for r in results:
        p = r["chosen_prompt"]
        by_prompt.setdefault(p, {"chosen": 0, "accepted": 0})
        by_prompt[p]["chosen"] += 1
        by_prompt[p]["accepted"] += int(r["accepted"])
    summary = {
        "sam_prompts": prompts, "judge_query": args.judge_query,
        "total": total, "accepted": accepted, "coverage": accepted / max(total, 1),
        "0826_accepted": sum(1 for r in results if r["session"] == "0826" and r["accepted"]),
        "0902_accepted": sum(1 for r in results if r["session"] == "0902" and r["accepted"]),
        "by_chosen_prompt": by_prompt,
        "judge_yes": sum(1 for r in results if (r["judge"] or {}).get("answer") == "yes"),
        "judge_no": sum(1 for r in results if (r["judge"] or {}).get("answer") == "no"),
    }
    args.out.write_text(json.dumps({"summary": summary, "results": results}, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
