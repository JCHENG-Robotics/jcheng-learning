#!/usr/bin/env python3
"""KIC-20261208-G1: canonical reconstruction of a raw PiPER LeRobot dataset.

State and action are reconstructed separately.  The state column is treated as
the measured stream and the action column as the recorded command candidate;
the script does not claim they are the same quantity.  Original timestamps and
row order are preserved.  No clipping is applied to arm values.

Usage:
    PYTHONPATH=src python3 scripts/kic_reconstruct_piper.py \
      --dataset /path/to/1127-20 \
      --out-dir evidence/20261208_kic/1127-20-reconstruction \
      --mapping piper_m100_100_calibrated_v1 \
      --applicability INFERRED
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jcheng_learning.lerobot.piper_semantics import (  # noqa: E402
    FIELD_NAMES,
    FIRMWARE_LIMITS_RAD,
    canonicalize,
    dataset_fingerprint,
    get_profile,
    limit_report,
)
from jcheng_learning.lerobot.v3_reader import LeRobotV3Reader  # noqa: E402


def _profile_fingerprint(profile) -> str:
    payload = {
        "mapping_id": profile.mapping_id,
        "version": profile.version,
        "source_unit": profile.source_unit,
        "signs": list(profile.signs),
        "zero_offsets_rad": list(profile.zero_offsets_rad),
        "calibration_deg": profile.calibration_deg,
        "gripper_stroke_m": profile.gripper_stroke_m,
        "gripper_mm_scale": profile.gripper_mm_scale,
    }
    return "sha256:" + hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _valid_mask(values: np.ndarray) -> np.ndarray:
    mask = np.isfinite(values).all(axis=1)
    for index, name in enumerate(FIELD_NAMES):
        lower, upper = FIRMWARE_LIMITS_RAD.get(name, (0.0, 0.1))
        if name == "gripper":
            lower, upper = 0.0, 0.0995
        mask &= (values[:, index] >= lower - 1e-9) & (values[:, index] <= upper + 1e-9)
    return mask


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--mapping", default="piper_m100_100_calibrated_v1")
    parser.add_argument("--applicability", default="INFERRED")
    parser.add_argument("--model-fingerprint", default=None)
    parser.add_argument("--recorder-evidence", action="append", default=[])
    args = parser.parse_args()
    root = Path(args.dataset)
    reader = LeRobotV3Reader(root)
    expected_names = tuple(f"{name}.pos" for name in FIELD_NAMES)
    if reader.state_names != expected_names:
        raise SystemExit(f"unexpected state names {reader.state_names}")
    if reader.action_names != expected_names:
        raise SystemExit(
            "unexpected action names "
            f"{reader.action_names}; expected {expected_names} in the canonical "
            "field order"
        )
    profile = get_profile(args.mapping)
    episodes: list[dict[str, object]] = []
    reconstructed: dict[str, np.ndarray] = {}
    total_frames = 0
    total_valid = 0
    total_urdf_violations = 0
    total_firmware_violations = 0
    for episode in reader.episodes():
        timestamps = np.asarray([frame.timestamp for frame in episode.frames], dtype=np.float64)
        raw_state = np.asarray([frame.state for frame in episode.frames], dtype=np.float64)
        raw_action = np.asarray([frame.action for frame in episode.frames], dtype=np.float64)
        state = canonicalize(raw_state, args.mapping)
        action = canonicalize(raw_action, args.mapping)
        valid = _valid_mask(state)
        dt = np.diff(timestamps)
        velocity = np.zeros_like(state)
        derivative_valid = dt > 0
        if len(timestamps) > 1:
            # A nonpositive interval is not a valid derivative: leave those
            # rows at zero and report the count instead of dividing by a
            # fabricated 1e-9 duration.
            velocity[1:][derivative_valid] = (
                np.diff(state, axis=0)[derivative_valid] / dt[derivative_valid, None]
            )
            first = np.flatnonzero(derivative_valid)
            if first.size:
                velocity[0] = velocity[1 + int(first[0])]
        state_report = limit_report(state)
        action_report = limit_report(action)
        urdf_violations = sum(item["urdf_violations"] for item in state_report.values())
        firmware_violations = sum(item["firmware_violations"] for item in state_report.values())
        total_frames += len(timestamps)
        total_valid += int(valid.sum())
        total_urdf_violations += urdf_violations
        total_firmware_violations += firmware_violations
        episode_id = f"ep_{episode.episode_index:04d}"
        reconstructed[f"{episode_id}_state"] = state.astype(np.float32)
        reconstructed[f"{episode_id}_action"] = action.astype(np.float32)
        reconstructed[f"{episode_id}_timestamp"] = timestamps.astype(np.float64)
        reconstructed[f"{episode_id}_valid"] = valid
        reconstructed[f"{episode_id}_velocity"] = velocity.astype(np.float32)
        episodes.append(
            {
                "episode_id": episode_id,
                "source_episode_index": episode.episode_index,
                "frames": len(timestamps),
                "duration_s": float(timestamps[-1] - timestamps[0]) if len(timestamps) else 0.0,
                "valid_frames": int(valid.sum()),
                "timestamp_monotonic": bool(np.all(dt >= 0)) if len(dt) else True,
                "duplicate_timestamps": int(np.count_nonzero(dt == 0)) if len(dt) else 0,
                "nonpositive_intervals": int(np.count_nonzero(dt <= 0)) if len(dt) else 0,
                "velocity_derivative_valid": int(np.count_nonzero(derivative_valid)),
                "median_dt_s": float(np.median(dt)) if len(dt) else None,
                "max_dt_s": float(dt.max()) if len(dt) else None,
                "state_invalid_frames": int(np.count_nonzero(~valid)),
                "state_urdf_violations": sum(item["urdf_violations"] for item in state_report.values()),
                "state_firmware_violations": sum(item["firmware_violations"] for item in state_report.values()),
                "state_max_abs_velocity_rad_s": float(np.max(np.abs(velocity[:, :6]))) if len(timestamps) else 0.0,
                "state_gripper_min_m": float(state[:, 6].min()) if len(timestamps) else None,
                "state_gripper_max_m": float(state[:, 6].max()) if len(timestamps) else None,
                "state_limits": state_report,
                "action_limits": action_report,
                "warnings": []
                if valid.all() and np.all(dt > 0)
                else ["NON_MONOTONIC_OR_INVALID_FRAME"],
            }
        )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "canonical_trajectories.npz", **reconstructed)
    manifest = {
        "schema": "jcheng.kic.historical_reconstruction.v1",
        "task": "KIC-20261208-G1",
        "dataset_root": str(root),
        "dataset_fingerprint": dataset_fingerprint(root),
        "mapping": {
            "mapping_id": profile.mapping_id,
            "version": profile.version,
            "source_unit": profile.source_unit,
            "signs": list(profile.signs),
            "zero_offsets_rad": list(profile.zero_offsets_rad),
            "calibration_deg": profile.calibration_deg,
            "gripper_stroke_m": profile.gripper_stroke_m,
            "status": profile.status,
            "fingerprint": _profile_fingerprint(profile),
            "applicability": args.applicability,
            "evidence": list(profile.evidence) + args.recorder_evidence,
        },
        "model_fingerprint": args.model_fingerprint,
        "fk_implementation": "jcheng-simulation:scripts/kic_reference_fk.py (separate run)",
        "source_semantics": {
            "state": "measured candidate; no recorder truth_source metadata was present",
            "action": "recorded command candidate; not assumed equal to state",
            "timestamp": "LeRobot per-episode relative seconds; preserved without resampling",
        },
        "episodes": episodes,
        "summary": {
            "episodes_total": len(episodes),
            "episodes_reconstructed": len(episodes),
            "frames_total": total_frames,
            "frames_valid": total_valid,
            "frames_invalid": total_frames - total_valid,
            "state_urdf_violations": total_urdf_violations,
            "state_firmware_violations": total_firmware_violations,
            "coverage": 1.0 if episodes else 0.0,
            "semantic_coverage": "INFERRED" if args.applicability != "VERIFIED" else "VERIFIED",
        },
        "read_only_source": True,
        "limitations": [
            "No recorder manifest/provenance was found next to 1127-20; the mapping is applied as INFERRED.",
            "The state column has no truth_source metadata; it is a measured candidate, not independently verified.",
            "No physical pose observation is available; this is not K2.",
            "Arm values are not clipped; out-of-limit frames are reported.",
        ],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with gzip.open(out_dir / "canonical_trajectories.json.gz", "wt", encoding="utf-8") as handle:
        json.dump(
            {
                "schema": "jcheng.kic.canonical_trajectories.v1",
                "joint_names": list(FIELD_NAMES),
                "episodes": [
                    {
                        "episode_id": episode["episode_id"],
                        "timestamps": reconstructed[f"{episode['episode_id']}_timestamp"].tolist(),
                        "state": reconstructed[f"{episode['episode_id']}_state"].tolist(),
                        "action": reconstructed[f"{episode['episode_id']}_action"].tolist(),
                        "valid": reconstructed[f"{episode['episode_id']}_valid"].astype(int).tolist(),
                    }
                    for episode in episodes
                ],
            },
            handle,
            separators=(",", ":"),
        )
    print(out_dir / "manifest.json")
    print(manifest["summary"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
