#!/usr/bin/env python3
"""Build the HXE-E03 action cache: active-wrist images plus state/history/future.

One sample = one frame in [lo, hi] of an episode with:
  - active wrist camera image and front image (224x224),
  - current 16-D state,
  - past 10 actions,
  - next 8 actions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

CLASSES = {"BE WTR": 0, "Coca-Cola": 1, "Sprite": 2}
CLASSES_INV = {v: k for k, v in CLASSES.items()}


def class_of(task: str) -> int | None:
    for key, value in CLASSES.items():
        if key in task:
            return value
    return None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, type=Path)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--lo", type=float, default=0.10)
    ap.add_argument("--hi", type=float, default=0.90)
    ap.add_argument("--episodes", default="all", help="'all' or 'a-b'")
    args = ap.parse_args()

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    root = args.raw / args.name
    ds = LeRobotDataset(f"local/{args.name}", root=str(root))
    tasks = pd.read_parquet(root / "meta/tasks.parquet").reset_index()
    task_by_index = dict(zip(tasks["task_index"], tasks["task"]))
    data_files = sorted((root / "data").glob("chunk-*/*.parquet"))
    data = pd.concat([pd.read_parquet(p) for p in data_files], ignore_index=True)

    args.out.mkdir(parents=True, exist_ok=True)
    wrist, front = [], []
    labels, tasks_out = [], []
    eps_out, frames_out, fracs_out = [], [], []
    state_out, history_out, future_out, now_out = [], [], [], []
    arms = []
    meta_rows = []

    episodes = sorted(int(e) for e in data["episode_index"].unique())
    if args.episodes != "all":
        lo, hi = (int(x) for x in args.episodes.split("-"))
        episodes = [e for e in episodes if lo <= e <= hi]
    for n, ep in enumerate(episodes, 1):
        row = ds.meta.episodes[ep]
        start, end = int(row["dataset_from_index"]), int(row["dataset_to_index"])
        length = end - start
        g = data[data["episode_index"] == ep].sort_values("frame_index")
        state = np.stack(g["observation.state"].values).astype(np.float32)
        action = np.stack(g["action"].values).astype(np.float32)
        task = str(task_by_index[int(g["task_index"].iloc[0])])
        cls = class_of(task)
        if cls is None:
            meta_rows.append({"episode": ep, "task": task, "kept": False,
                              "reason": "excluded class"})
            continue
        rg, lg = float(np.ptp(state[:, 15])), float(np.ptp(state[:, 14]))
        if rg > 0.1:
            arm, cam = "R", "observation.images.wrist_right"
        elif lg > 0.1:
            arm, cam = "L", "observation.images.wrist_left"
        else:
            meta_rows.append({"episode": ep, "task": task, "kept": False,
                              "reason": "no gripper actuation"})
            continue
        kept = 0
        for frac in np.linspace(args.lo, args.hi, args.frames):
            i = int((length - 1) * frac)
            if i < 10 or i + 8 > length:
                continue
            item = ds[int(start + i)]
            for key, bucket in ((cam, wrist), ("observation.images.front", front)):
                img = item[key]
                arr = (img.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                arr = np.asarray(Image.fromarray(arr).resize((args.size, args.size), Image.BILINEAR))
                bucket.append(arr)
            labels.append(cls)
            tasks_out.append(task)
            eps_out.append(ep)
            frames_out.append(i)
            fracs_out.append(float(frac))
            state_out.append(state[i])
            history_out.append(action[i - 10:i].reshape(-1))
            future_out.append(action[i:i + 8])
            now_out.append(action[i])
            arms.append(arm)
            kept += 1
        meta_rows.append({"episode": ep, "task": task, "class": CLASSES_INV[cls],
                          "kept": kept > 0, "frames": kept, "arm": arm,
                          "right_grip_range": rg, "left_grip_range": lg})
        if n % 20 == 0 or n == len(episodes):
            print(f"{args.name}: {n}/{len(episodes)} episodes, {len(labels)} samples", flush=True)

    npz = args.out / f"{args.name}.npz"
    np.savez(
        npz,
        wrist=np.stack(wrist), front=np.stack(front),
        label=np.array(labels, dtype=np.int16), task=np.array(tasks_out),
        episode=np.array(eps_out, dtype=np.int32), frame=np.array(frames_out, dtype=np.int32),
        frac=np.array(fracs_out, dtype=np.float32),
        state=np.stack(state_out), history=np.stack(history_out),
        future=np.stack(future_out), action_now=np.stack(now_out),
        arm=np.array(arms),
    )
    manifest = {
        "name": args.name,
        "raw_root": str(root),
        "episodes_requested": len(episodes),
        "episodes_kept": len({m["episode"] for m in meta_rows if m.get("kept")}),
        "samples": len(labels),
        "frames_per_episode": args.frames,
        "window": [args.lo, args.hi],
        "size": args.size,
        "classes": {k: sum(1 for x in labels if x == v) for k, v in CLASSES.items()},
        "arms": {a: arms.count(a) for a in sorted(set(arms))},
        "sha256": _sha256(npz),
        "episodes": meta_rows,
    }
    (args.out / f"{args.name}.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("saved", npz, "samples", len(labels), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
