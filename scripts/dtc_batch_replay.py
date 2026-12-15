#!/usr/bin/env python3
"""DTC workstream E — batch offline replay of every authorised episode.

Reuses `replay_observation` (validated reader, SHA256SUMS). Observation-only:
no command is published and there is no motion authority.

Usage:
    JCHENG_OCU_REAL_DATASET=/path/to/dataset \
      python3 scripts/dtc_batch_replay.py --out report.json
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jcheng_learning.native.reader import NativeDatasetReader  # noqa: E402
from jcheng_learning.replay import replay_all  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=os.environ.get("JCHENG_OCU_REAL_DATASET", ""))
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    if not args.dataset:
        print("dataset is required", file=sys.stderr)
        return 2

    reader = NativeDatasetReader(Path(args.dataset), verify=True)
    episode_ids = [episode.episode_id for episode in reader.episodes()]
    results = []
    failures = []
    # One integrity verification for the dataset; replay_all reuses the reader.
    for report in replay_all(args.dataset):
        item = report.to_dict()
        results.append({
            "episode_id": item["episode_id"],
            "frame_count": item["frame_count"],
            "valid_frames": item["valid_frames"],
            "duration_ns": item["duration_ns"],
            "monotonic": item["monotonic"],
            "digest": item["digest"],
            "state_measurement_max_abs_diff": item["state_measurement_max_abs_diff"],
        })
    replayed = {item["episode_id"] for item in results}
    for episode_id in episode_ids:
        if episode_id not in replayed:
            failures.append({"episode_id": episode_id, "error": "not replayed"})

    digests = [item["digest"] for item in results]
    measurement_differences = (
        item["state_measurement_max_abs_diff"]
        for item in results
        if item["state_measurement_max_abs_diff"] is not None
    )
    payload = {
        "task": "DTC-20261206-G1",
        "workstream": "E-batch-replay",
        "offline_only": True,
        "hardware_access": False,
        "dataset_id": reader.dataset_id,
        "dataset_fingerprint": reader.root_hash,
        "source_class": reader.manifest.get("source_class"),
        "mode": "OBSERVATION",
        "motion_authority": "none",
        "episodes_total": len(episode_ids),
        "episodes_replayed": len(results),
        "episodes_failed": len(failures),
        "frames_total": sum(item["frame_count"] for item in results),
        "all_monotonic": all(item["monotonic"] for item in results),
        "max_state_reconstruction_error": max(measurement_differences, default=None),
        "unique_digests": len(set(digests)),
        "digests_unique": len(set(digests)) == len(digests),
        "coverage": (len(results) / len(episode_ids)) if episode_ids else 0.0,
        "failures": failures,
        "episodes": results,
    }
    text = json.dumps(payload, indent=2, sort_keys=True)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
        print(f"wrote {out}")
    else:
        print(text)
    return 0 if not failures and payload["all_monotonic"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
