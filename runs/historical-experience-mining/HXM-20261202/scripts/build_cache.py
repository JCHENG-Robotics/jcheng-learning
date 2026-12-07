#!/usr/bin/env python3
"""Build a canonical, analysis-ready cache of the legacy JCR_MMR_002 dual-arm corpus.

Reads the raw LeRobot v3 exports (read-only) and re-applies exactly the same
semantics as the native importer in this branch:

* column order is derived from the source feature names (never assumed),
* one startup frame per episode is dropped,
* 0815 is restricted to episodes 17..116 (the native selection).

Writes per-episode .npz plus an index parquet under the operator-side run root.
The raw corpus is opened read-only and never modified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

CANONICAL = [
    "left_joint1", "left_joint2", "left_joint3", "left_joint4",
    "left_joint5", "left_joint6", "left_joint7", "left_gripper",
    "right_joint1", "right_joint2", "right_joint3", "right_joint4",
    "right_joint5", "right_joint6", "right_joint7", "right_gripper",
]

# dataset_id -> (raw directory name, first_episode, last_episode or None)
SPECS = {
    "jcr-mmr-002-20260812-dualarm-123": ("0813-120-fix", None, None),
    "jcr-mmr-002-20260814-coke-17": ("0814-16", None, None),
    "jcr-mmr-002-20260815-dualarm-117": ("0815", 17, 116),
    "jcr-mmr-002-20260817-coke-29": ("0817", None, None),
    "jcr-mmr-002-20260818-coke-sprite-102": ("0818", None, None),
    "jcr-mmr-002-20260819-0826-cumulative-181": ("0826", None, None),
    "jcr-mmr-002-20260827-0828-bewtr-200": ("0826-200", None, None),
    "jcr-mmr-002-20260827-0831-cumulative-226": ("0902", None, None),
}

# Native manifest, used as the independent reference for the frame count.
NATIVE_FRAMES = {
    "jcr-mmr-002-20260812-dualarm-123": (123, 85214),
    "jcr-mmr-002-20260814-coke-17": (17, 12153),
    "jcr-mmr-002-20260815-dualarm-117": (100, 67761),
    "jcr-mmr-002-20260817-coke-29": (29, 17856),
    "jcr-mmr-002-20260818-coke-sprite-102": (102, 51974),
    "jcr-mmr-002-20260819-0826-cumulative-181": (181, 86791),
    "jcr-mmr-002-20260827-0828-bewtr-200": (200, 121331),
    "jcr-mmr-002-20260827-0831-cumulative-226": (226, 122173),
}


def semantic(leaf: str) -> str:
    leaf = leaf.lower()
    side = "left" if "left" in leaf else "right" if "right" in leaf else None
    if side is None:
        raise ValueError(f"no side in {leaf}")
    if "gripper" in leaf:
        return f"{side}_gripper"
    m = re.search(r"joint_?0*(\d+)", leaf)
    if not m:
        raise ValueError(f"no joint number in {leaf}")
    return f"{side}_joint{int(m.group(1))}"


def permutation(names: list[str]) -> list[int]:
    positions = {}
    for i, name in enumerate(names):
        sem = semantic(name.split(".")[-1])
        if sem in positions:
            raise ValueError(f"duplicate semantic name {sem}")
        positions[sem] = i
    missing = [c for c in CANONICAL if c not in positions]
    if missing:
        raise ValueError(f"missing {missing}")
    return [positions[c] for c in CANONICAL]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    out = args.out
    (out / "episodes").mkdir(parents=True, exist_ok=True)
    index_rows = []
    totals = {"datasets": 0, "episodes": 0, "frames": 0}

    for dataset_id, (dirname, first_ep, last_ep) in SPECS.items():
        raw = args.raw_root / dirname
        info = json.loads((raw / "meta" / "info.json").read_text())
        st_perm = permutation(info["features"]["observation.state"]["names"]["motors"])
        ac_perm = permutation(info["features"]["action"]["names"]["motors"])
        tasks = pq.read_table(raw / "meta" / "tasks.parquet").to_pandas()
        task_names = {int(r.task_index): str(r.Index) for r in tasks.itertuples()}

        files = sorted((raw / "data").glob("chunk-*/*.parquet"))
        table = pq.read_table(files, columns=[
            "episode_index", "frame_index", "timestamp", "source.timestamp_ms",
            "source.alignment_error_ms", "observation.state", "action", "task_index",
        ])
        df = table.to_pandas()
        df = df.sort_values(["episode_index", "frame_index"], kind="stable")

        ds_dir = out / "episodes" / dataset_id
        ds_dir.mkdir(parents=True, exist_ok=True)
        n_eps = n_frames = 0
        for ep_idx, g in df.groupby("episode_index", sort=True):
            ep_idx = int(ep_idx)
            if first_ep is not None and not (first_ep <= ep_idx <= last_ep):
                continue
            # Drop the leading teleop-initialization frame (native semantics).
            g = g.iloc[1:]
            if len(g) == 0:
                continue
            state = np.stack(g["observation.state"].to_numpy()).astype(np.float32)[:, st_perm]
            action = np.stack(g["action"].to_numpy()).astype(np.float32)[:, ac_perm]
            ts = g["timestamp"].to_numpy(dtype=np.float64)
            src_ms = g["source.timestamp_ms"].to_numpy(dtype=np.float64)
            align = np.stack(g["source.alignment_error_ms"].to_numpy()).astype(np.float32)
            frame_idx = g["frame_index"].to_numpy(dtype=np.int64)
            task_idx = int(g["task_index"].iloc[0])

            ep_id = f"ep_{ep_idx:04d}"
            np.savez_compressed(
                ds_dir / f"{ep_id}.npz",
                state=state, action=action, t_s=ts, source_ms=src_ms,
                align_ms=align, frame_index=frame_idx,
                task_index=np.array([task_idx], dtype=np.int64),
                dataset_id=np.array([dataset_id]), episode_index=np.array([ep_idx]),
            )
            digest = hashlib.sha256(action.tobytes()).hexdigest()[:16]
            index_rows.append({
                "dataset_id": dataset_id, "source_dir": dirname, "episode_id": ep_id,
                "source_episode_index": ep_idx, "n_frames": len(g),
                "duration_s": float(ts[-1] - ts[0]) if len(ts) > 1 else 0.0,
                "task_index": task_idx, "task": task_names.get(task_idx, "unknown"),
                "action_sha256_16": digest,
                "t_first_s": float(ts[0]), "t_last_s": float(ts[-1]),
                "src_ms_first": float(src_ms[0]), "src_ms_last": float(src_ms[-1]),
            })
            n_eps += 1
            n_frames += len(g)

        exp_eps, exp_frames = NATIVE_FRAMES[dataset_id]
        status = "ok" if (n_eps, n_frames) == (exp_eps, exp_frames) else "MISMATCH"
        print(f"{dataset_id:44s} eps={n_eps:4d}/{exp_eps:<4d} frames={n_frames:6d}/{exp_frames:<6d} {status}")
        if status != "ok":
            return 2
        totals["datasets"] += 1
        totals["episodes"] += n_eps
        totals["frames"] += n_frames

    import pandas as pd
    pd.DataFrame(index_rows).to_parquet(out / "episode_index.parquet", index=False)
    (out / "cache_manifest.json").write_text(json.dumps({
        "schema": "jcheng.hxm.jcr-mmr-002-cache.v1",
        "raw_root": str(args.raw_root),
        "canonical_order": CANONICAL,
        "drop_startup_frames": 1,
        "totals": totals,
        "verified_against": "phase1-legacy-jcr_mmr_002/manifests/native-sha256.tsv",
    }, indent=2) + "\n")
    print(f"TOTAL datasets={totals['datasets']} episodes={totals['episodes']} frames={totals['frames']}")
    return 0 if (totals["episodes"], totals["frames"]) == (978, 565253) else 1


if __name__ == "__main__":
    sys.exit(main())
