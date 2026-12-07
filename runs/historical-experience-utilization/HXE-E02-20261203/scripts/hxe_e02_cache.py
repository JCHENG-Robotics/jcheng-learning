#!/usr/bin/env python3
"""Build the HXE-E02 active-wrist image cache from JCR_MMR_002 LeRobot v3 exports.

One sample = 8 frames in the near-grasp window, active wrist (right) and front.
The cache is written outside the repository; this script only reads the raw data.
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
    ap.add_argument("--raw", required=True, type=Path, help="root containing <name>/")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--lo", type=float, default=0.50)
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
    state = np.stack(data["observation.state"].values)
    action = np.stack(data["action"].values)

    if args.episodes == "all":
        episodes = sorted(int(e) for e in data["episode_index"].unique())
    else:
        lo, hi = (int(x) for x in args.episodes.split("-"))
        episodes = [e for e in sorted(int(x) for x in data["episode_index"].unique()) if lo <= e <= hi]

    args.out.mkdir(parents=True, exist_ok=True)
    wrist, front, labels, tasks_out = [], [], [], []
    eps_out, frames_out, fracs_out, states_out, actions_out = [], [], [], [], []
    arm_right = []
    meta_rows = []

    for n, ep in enumerate(episodes, 1):
        row = ds.meta.episodes[ep]
        start, end = int(row["dataset_from_index"]), int(row["dataset_to_index"])
        length = end - start
        ep_data = data[data["episode_index"] == ep]
        ep_state = np.stack(ep_data["observation.state"].values)
        ep_action = np.stack(ep_data["action"].values)
        task = str(task_by_index[int(ep_data["task_index"].iloc[0])])
        cls = class_of(task)
        if cls is None:
            meta_rows.append({"episode": ep, "task": task, "class": None, "kept": False,
                              "reason": "excluded class"})
            continue
        right_grip_range = float(np.ptp(ep_state[:, 15]))
        left_grip_range = float(np.ptp(ep_state[:, 14]))
        if right_grip_range <= 0.1:
            meta_rows.append({"episode": ep, "task": task, "class": CLASSES_INV[cls], "kept": False,
                              "reason": "right gripper not actuated",
                              "right_grip_range": right_grip_range})
            continue
        idxs = [min(end - 1, start + int((length - 1) * f))
                for f in np.linspace(args.lo, args.hi, args.frames)]
        for idx, frac in zip(idxs, np.linspace(args.lo, args.hi, args.frames)):
            item = ds[int(idx)]
            for key, bucket in (("observation.images.wrist_right", wrist),
                                ("observation.images.front", front)):
                img = item[key]
                arr = (img.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                arr = np.asarray(Image.fromarray(arr).resize((args.size, args.size), Image.BILINEAR))
                bucket.append(arr)
            labels.append(cls)
            tasks_out.append(task)
            eps_out.append(ep)
            frames_out.append(int(idx - start))
            fracs_out.append(float(frac))
            states_out.append(ep_state[int(idx - start)].astype(np.float32))
            actions_out.append(ep_action[int(idx - start)].astype(np.float32))
            arm_right.append(True)
        meta_rows.append({"episode": ep, "task": task, "class": CLASSES_INV[cls], "kept": True,
                          "frames": len(idxs), "right_grip_range": right_grip_range,
                          "left_grip_range": left_grip_range})
        if n % 10 == 0 or n == len(episodes):
            print(f"{args.name}: {n}/{len(episodes)} episodes, {len(labels)} samples", flush=True)

    npz = args.out / f"{args.name}.npz"
    np.savez(
        npz,
        wrist=np.stack(wrist), front=np.stack(front),
        label=np.array(labels, dtype=np.int16),
        task=np.array(tasks_out), episode=np.array(eps_out, dtype=np.int32),
        frame=np.array(frames_out, dtype=np.int32), frac=np.array(fracs_out, dtype=np.float32),
        state=np.stack(states_out), action=np.stack(actions_out),
        arm_right=np.array(arm_right, dtype=bool),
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
        "episode_classes": {
            k: len({e for e, c in zip(eps_out, labels) if c == v}) for k, v in CLASSES.items()
        },
        "sha256": _sha256(npz),
        "episodes": meta_rows,
    }
    (args.out / f"{args.name}.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("saved", npz, "samples", len(labels), flush=True)
    return 0


CLASSES_INV = {v: k for k, v in CLASSES.items()}

if __name__ == "__main__":
    raise SystemExit(main())
