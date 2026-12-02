#!/usr/bin/env python3
"""Build a small 64x64 image/action cache for HXE-E01 (once, offline)."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, type=Path)
    ap.add_argument("--name", required=True)
    ap.add_argument("--episodes", default="0-180")
    ap.add_argument("--frames-per-episode", type=int, default=8)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    a, b = args.episodes.split("-")
    eps = list(range(int(a), int(b) + 1))
    ds = LeRobotDataset(f"local/{args.name}", root=str(args.raw / args.name))
    front, wrist, actions, states, tasks, ep_ids, frame_ids = [], [], [], [], [], [], []
    for ep in eps:
        row = ds.meta.episodes[ep]
        start, end = int(row["dataset_from_index"]), int(row["dataset_to_index"])
        idxs = np.linspace(start, end - 1, args.frames_per_episode).astype(int)
        for i in idxs:
            item = ds[int(i)]
            for key, bucket in (("observation.images.front", front), ("observation.images.wrist_left", wrist)):
                img = item[key].unsqueeze(0)
                img = F.interpolate(img, size=(64, 64), mode="bilinear", align_corners=False)
                bucket.append((img[0].clamp(0, 1) * 255).byte().permute(1, 2, 0).numpy())
            actions.append(item["action"].float().numpy())
            states.append(item["observation.state"].float().numpy())
            tasks.append(str(item["task"]))
            ep_ids.append(ep)
            frame_ids.append(int(item["frame_index"]))
        print(f"{args.name} ep{ep} done", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / f"{args.name}.npz",
                        front=np.stack(front), wrist=np.stack(wrist),
                        action=np.stack(actions), state=np.stack(states),
                        task=np.array(tasks), episode=np.array(ep_ids, dtype=np.int32),
                        frame=np.array(frame_ids, dtype=np.int32))
    (args.out / f"{args.name}.json").write_text(json.dumps({
        "name": args.name, "episodes": eps, "samples": len(actions),
        "frames_per_episode": args.frames_per_episode}, indent=2) + "\n")
    print("saved", args.out / f"{args.name}.npz", flush=True)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
