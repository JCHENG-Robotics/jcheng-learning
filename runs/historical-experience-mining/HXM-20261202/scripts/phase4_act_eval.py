#!/usr/bin/env python3
"""Phase 4 evaluation: ACT visual baseline on held-out and unseen sessions.

ACT predicts the current action from current images + state. ZOH/CV baselines
use only past actions, so the comparison measures the contribution of the
current visual observation, not a clean architecture ablation.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

RAW = Path(os.environ.get("HXM_RAW_ROOT", "olddatasets/数据集备份"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--train-dataset", default="0826-200")
    ap.add_argument("--eval-episodes", default="40-49")
    ap.add_argument("--cross-dataset", default="0902")
    ap.add_argument("--cross-episodes", default="0-19")
    ap.add_argument("--stride", type=int, default=5)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.act.processor_act import make_act_pre_post_processors

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy = ACTPolicy.from_pretrained(args.checkpoint, local_files_only=True).to(device).eval()

    def parse_range(s):
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))

    def eval_dataset(name: str, episodes):
        # load the full local dataset and filter episodes by frame metadata;
        # passing `episodes=` triggers a Hub metadata check on some exports
        ds = LeRobotDataset(f"local/{name}", root=str(RAW / name))
        wanted = set(episodes)
        pre, post = make_act_pre_post_processors(policy.config, ds.meta.stats)
        keys = ["observation.images.front", "observation.images.wrist_left",
                "observation.images.wrist_right", "observation.state"]
        errs, zoh_errs, cv_errs, state_errs = [], [], [], []
        # use episode boundaries from the flattened dataset
        indices = []
        for ep in wanted:
            row = ds.meta.episodes[ep]
            for i in range(int(row["dataset_from_index"]), int(row["dataset_to_index"]), args.stride):
                indices.append(i)
        for i in indices:
            item = ds[i]
            ep = int(item["episode_index"]); fr = int(item["frame_index"])
            batch = {k: item[k].unsqueeze(0).to(device) for k in keys}
            batch["task"] = [item["task"]]
            with torch.no_grad():
                batch = pre(batch)
                pred = policy.predict_action_chunk(batch)[:, 0]
                pred = post(pred)[0].float().cpu().numpy()
            true = item["action"].float().numpy()
            errs.append(np.abs(pred - true))
            state_errs.append(np.abs(item["observation.state"].float().numpy() - true))
            if fr >= 2:
                prev = ds[i - 1]["action"].float().numpy()
                prev2 = ds[i - 2]["action"].float().numpy()
                zoh_errs.append(np.abs(prev - true))
                cv_errs.append(np.abs(prev + (prev - prev2) - true))
        e = np.stack(errs)
        return {
            "dataset": name, "episodes": episodes, "samples": int(len(e)),
            "act_mae": float(e.mean()),
            "act_per_joint_mae": e.mean(axis=0).round(5).tolist(),
            "act_left_mae": float(e[:, :7].mean()), "act_right_mae": float(e[:, 8:15].mean()),
            "act_gripper_mae": float(e[:, [7, 15]].mean()),
            "state_copy_mae": float(np.stack(state_errs).mean()) if state_errs else None,
            "zoh_mae": float(np.stack(zoh_errs).mean()) if zoh_errs else None,
            "cv_mae": float(np.stack(cv_errs).mean()) if cv_errs else None,
            "act_beats_state_copy": bool(state_errs and e.mean() < np.stack(state_errs).mean()),
            "act_beats_zoh": bool(zoh_errs and e.mean() < np.stack(zoh_errs).mean()),
            "act_beats_cv": bool(cv_errs and e.mean() < np.stack(cv_errs).mean()),
        }

    in_dist = eval_dataset(args.train_dataset, parse_range(args.eval_episodes))
    cross = eval_dataset(args.cross_dataset, parse_range(args.cross_episodes))
    (args.out / "act_eval.json").write_text(json.dumps({
        "checkpoint": str(args.checkpoint).replace(os.environ.get("HXM_OPERATOR_ROOT", "\0"), "$HXM_OPERATOR_ROOT"),
        "protocol": "ACT current observation -> current action; baselines use past actions (different information set)",
        "truth": "offline teleop command target, not closed-loop task success",
        "in_distribution": in_dist,
        "cross_session": cross,
    }, indent=2) + "\n")
    print(json.dumps({"in_distribution": in_dist, "cross_session": cross}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
