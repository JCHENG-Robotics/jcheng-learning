#!/usr/bin/env python3
"""HXE-E11: expand accepted BE WTR episodes to all 8 frames with SAM3+Qwen."""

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


def request(url, image_b64, sam_prompt, judge_query):
    body = json.dumps({"image_b64": image_b64, "sam_prompt": sam_prompt,
                       "judge_query": judge_query}).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True, type=Path)
    ap.add_argument("--session", required=True)
    ap.add_argument("--e10-batch", required=True, type=Path)
    ap.add_argument("--url", default="http://127.0.0.1:18091/infer")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--overlays", required=True, type=Path)
    ap.add_argument("--sam-prompts", default="transparent glass bottle,clear glass bottle")
    ap.add_argument("--judge-query", default=JUDGE_QUERY)
    ap.add_argument("--min-p-yes", type=float, default=0.8)
    ap.add_argument("--max-colour", type=float, default=0.05)
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.overlays.mkdir(parents=True, exist_ok=True)
    prompts = [p.strip() for p in args.sam_prompts.split(",") if p.strip()]

    jsonl_path = args.out.with_suffix(".jsonl")
    done = {}
    if jsonl_path.exists():
        for line in jsonl_path.read_text().splitlines():
            try:
                r = json.loads(line)
                done[(r["session"], int(r["episode"]), int(r["frame"]))] = r
            except Exception:
                pass
    print(f"resume: {len(done)} frames already checkpointed", flush=True)

    e10 = json.loads(args.e10_batch.read_text())
    accepted_eps = sorted({int(x["episode"]) for x in e10["results"]
                           if x["session"] == args.session and x["accepted"]})
    z = np.load(args.cache)
    frames = []
    for ep in accepted_eps:
        idxs = np.where((z["episode"] == ep) & (z["label"] == 0))[0]
        frames.extend(int(i) for i in idxs)

    results = []
    for n, i in enumerate(frames, 1):
        key = (args.session, int(z["episode"][i]), int(z["frame"][i]))
        if key in done:
            results.append(done[key])
            continue
        rgb = z["wrist"][i]
        image_b64 = b64_png(rgb)
        attempts, chosen = [], None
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
                    "accepted": bool(accepted), "mask_rle": res.get("mask_rle")}
            attempts.append(item)
            if chosen is None or (item["accepted"] and not chosen["accepted"]):
                chosen = item
            if item["accepted"]:
                break
        overlay = None
        if chosen and chosen.get("bbox") and chosen.get("mask_rle"):
            mask = decode_mask(chosen["mask_rle"], rgb.shape[:2])
            arr = (rgb.astype(np.float32) * 0.35).astype(np.uint8)
            arr[mask] = rgb[mask]
            im = Image.fromarray(arr)
            d = ImageDraw.Draw(im)
            d.rectangle(chosen["bbox"], outline=(255, 0, 0), width=2)
            name = f"{args.session}_{int(z['episode'][i]):03d}_{int(z['frame'][i]):03d}_{'accept' if chosen['accepted'] else 'reject'}.png"
            overlay = args.overlays / name
            im.save(overlay)
        result = {
            "session": args.session, "episode": int(z["episode"][i]), "frame": int(z["frame"][i]),
            "accepted": bool(chosen and chosen["accepted"]),
            "chosen_prompt": chosen["prompt"] if chosen else None,
            "score": chosen["score"] if chosen else None,
            "judge": chosen["judge"] if chosen else None,
            "mask_colours": chosen["mask_colours"] if chosen else None,
            "bbox": chosen["bbox"] if chosen else None,
            "attempts": [{k: v for k, v in a.items() if k != "mask_rle"} for a in attempts],
            "overlay": "overlays/" + Path(overlay).name if overlay else None,
        }
        results.append(result)
        with jsonl_path.open("a") as f:
            f.write(json.dumps(result) + "\n")
            f.flush()
        if n % 20 == 0:
            print(args.session, n, len(frames), flush=True)

    total = len(results)
    accepted = sum(1 for r in results if r["accepted"])
    summary = {
        "session": args.session, "accepted_episodes": accepted_eps,
        "total_frames": total, "accepted": accepted, "coverage": accepted / max(total, 1),
        "by_chosen_prompt": {
            p: {"chosen": sum(1 for r in results if r["chosen_prompt"] == p),
                "accepted": sum(1 for r in results if r["chosen_prompt"] == p and r["accepted"])}
            for p in prompts
        },
    }
    args.out.write_text(json.dumps({"summary": summary, "results": results}, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
