#!/usr/bin/env python3
"""KIC-20261208-G1.1: explain the 94 residual reference states.

The G1 set comparison reported 26,033 / 26,127 exact rounded matches.  This
script tests the stronger sequential hypothesis: the canonical native dataset
is an ordered subsequence of the mapped reference capture, with 586 frames
dropped by the documented duplicate-image import.  It separates:

* mapping discrepancies (a native state not present in the raw sequence);
* dropped frames whose state is duplicated elsewhere in the native data;
* dropped frames whose state is unique in the raw sequence.

Usage:
    PYTHONPATH=src python3 scripts/kic_residual_analysis.py \
      --raw /path/to/piper_20261129_085556_train \
      --native /path/to/own-real-piper_x-20261129-000004 \
      --out-dir evidence/20261208_kic
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jcheng_learning.lerobot.piper_semantics import canonicalize  # noqa: E402

FIELD_NAMES = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "gripper")
TOL = 1e-6


def _read_native(root: Path) -> list[np.ndarray]:
    episodes = []
    for episode_dir in sorted(root.glob("episodes/ep_*")):
        states = []
        with (episode_dir / "frames.jsonl").open(encoding="utf-8") as handle:
            for line in handle:
                states.append(json.loads(line)["observation"]["state"])
        episodes.append(np.asarray(states, dtype=np.float64))
    return episodes


def _stats(values: np.ndarray) -> dict[str, float | None]:
    if values.size == 0:
        return {key: None for key in ("min", "max", "mean", "median", "rmse", "p95", "p99")}
    return {
        "min": float(values.min()),
        "max": float(values.max()),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "rmse": float(math.sqrt(float(np.mean(values**2)))),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
    }


def _format(value: float | None, spec: str) -> str:
    return format(value, spec) if value is not None else "unavailable"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", required=True)
    parser.add_argument("--native", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--tolerance", type=float, default=TOL)
    args = parser.parse_args()
    if not math.isfinite(args.tolerance) or args.tolerance < 0:
        parser.error("tolerance must be finite and non-negative")
    raw_root = Path(args.raw)
    native_root = Path(args.native)
    table = pq.read_table(raw_root / "data/chunk-000/file-000.parquet").to_pydict()
    raw = np.asarray(table["observation.state"], dtype=np.float64)
    episode_index = np.asarray(table["episode_index"], dtype=np.int64)
    frame_index = np.asarray(table["frame_index"], dtype=np.int64)
    timestamps = np.asarray(table["timestamp"], dtype=np.float64)
    mapped = canonicalize(raw)
    native_episodes = _read_native(native_root)
    native_all = np.concatenate(native_episodes) if native_episodes else np.zeros((0, 7))
    native_keys = {tuple(np.round(row, 8)) for row in native_all}

    matched_residuals: list[np.ndarray] = []
    skipped_rows: list[dict[str, object]] = []
    episode_summary = []
    for episode in range(len(native_episodes)):
        raw_index = np.flatnonzero(episode_index == episode)
        raw_episode = mapped[raw_index]
        native = native_episodes[episode]
        cursor = 0
        skipped: list[int] = []
        matched = 0
        max_residual = 0.0
        for native_row in native:
            while cursor < len(raw_episode) and not np.allclose(
                raw_episode[cursor], native_row, atol=args.tolerance, rtol=0.0
            ):
                skipped.append(cursor)
                cursor += 1
            if cursor >= len(raw_episode):
                break
            residual = np.abs(raw_episode[cursor] - native_row)
            max_residual = max(max_residual, float(residual.max()))
            matched_residuals.append(residual)
            matched += 1
            cursor += 1
        skipped.extend(range(cursor, len(raw_episode)))
        for offset in skipped:
            row = raw_episode[offset]
            key = tuple(np.round(row, 8))
            unique = key not in native_keys
            distances = np.linalg.norm(native_all - row, axis=1)
            nearest = int(np.argmin(distances)) if len(native_all) else -1
            nearest_distance = float(distances[nearest]) if nearest >= 0 else None
            signed = row - native_all[nearest] if nearest >= 0 else np.full(7, np.nan)
            # Consecutive run length ending at this skipped frame.
            run = 1
            probe = len(skipped_rows) - 1
            while probe >= 0 and skipped_rows[probe]["episode"] == episode and skipped_rows[probe]["raw_offset"] == offset - run:
                run += 1
                probe -= 1
            skipped_rows.append(
                {
                    "episode": episode,
                    "raw_offset": offset,
                    "raw_frame_index": int(frame_index[raw_index[offset]]),
                    "timestamp_s": float(timestamps[raw_index[offset]]),
                    "raw_values": [float(value) for value in raw[raw_index[offset]]],
                    "mapped_values": [float(value) for value in row],
                    "unique_state_in_native": bool(unique),
                    "nearest_native_global_index": nearest,
                    "nearest_distance": nearest_distance,
                    "signed_difference_to_nearest": [float(value) for value in signed],
                    "consecutive_skipped_run_all_frames": run,
                }
            )
        episode_summary.append(
            {
                "episode": episode,
                "raw_frames": int(len(raw_episode)),
                "native_frames": int(len(native)),
                "matched": matched,
                "skipped": len(skipped),
                "skipped_unique": sum(1 for item in skipped_rows if item["episode"] == episode and item["unique_state_in_native"]),
                "unmatched_native": len(native) - matched,
                "max_matched_residual": max_residual,
            }
        )

    matched_array = np.asarray(matched_residuals) if matched_residuals else np.zeros((0, 7))
    unique_rows = [row for row in skipped_rows if row["unique_state_in_native"]]
    duplicate_rows = [row for row in skipped_rows if not row["unique_state_in_native"]]
    signed_unique = np.asarray([row["signed_difference_to_nearest"] for row in unique_rows]) if unique_rows else np.zeros((0, 7))
    per_joint = {}
    for index, name in enumerate(FIELD_NAMES):
        per_joint[name] = {
            "matched_abs_residual": _stats(matched_array[:, index]) if len(matched_array) else _stats(np.zeros(0)),
            "unique_skipped_signed_to_nearest": _stats(signed_unique[:, index]) if len(signed_unique) else _stats(np.zeros(0)),
            "unique_skipped_abs_to_nearest": _stats(np.abs(signed_unique[:, index])) if len(signed_unique) else _stats(np.zeros(0)),
        }
    all_run_lengths = {}
    for row in skipped_rows:
        run = int(row["consecutive_skipped_run_all_frames"])
        all_run_lengths[run] = all_run_lengths.get(run, 0) + 1
    unique_run_lengths = {}
    by_episode: dict[int, list[int]] = {}
    for row in unique_rows:
        by_episode.setdefault(int(row["episode"]), []).append(int(row["raw_offset"]))
    for offsets in by_episode.values():
        offsets.sort()
        run = 1
        for previous, current in zip(offsets, offsets[1:]):
            if current == previous + 1:
                run += 1
            else:
                unique_run_lengths[run] = unique_run_lengths.get(run, 0) + 1
                run = 1
        unique_run_lengths[run] = unique_run_lengths.get(run, 0) + 1
    episode_counts = {}
    for row in unique_rows:
        episode_counts[int(row["episode"])] = episode_counts.get(int(row["episode"]), 0) + 1
    matched_total = len(matched_array)
    max_residual = float(matched_array.max()) if matched_total else None
    aligned = (
        (len(native_episodes), len(raw), len(native_all), matched_total, len(skipped_rows), len(unique_rows))
        == (51, 26127, 25541, 25541, 586, 94)
        and set(episode_index) == set(range(51))
        and max_residual is not None and max_residual <= TOL
    )
    findings = (
        [
            "All native states match an ordered subsequence of mapped raw states within tolerance.",
            "The skipped count agrees with the documented 586-frame image-dedup count.",
            "Of the skipped states, 94 do not occur in the native state sequence.",
        ] if aligned else [
            "The reference episode/frame counts, ordered state matches or residual tolerance differ.",
            "The skipped frames cannot be attributed from this state-only comparison.",
        ]
    )
    payload = {
        "schema": "jcheng.kic.residual_analysis.v1",
        "task": "KIC-20261208-G1.1",
        "raw_dataset": raw_root.name,
        "native_dataset": native_root.name,
        "raw_frames": int(len(raw)),
        "native_frames": int(len(native_all)),
        "episodes": len(native_episodes),
        "compatibility_tolerance": args.tolerance,
        "native_states_matched_in_order": matched_total,
        "native_states_unmatched": len(native_all) - matched_total,
        "skipped_raw_frames": len(skipped_rows),
        "skipped_unique_state_frames": len(unique_rows),
        "skipped_duplicate_state_frames": len(duplicate_rows),
        "max_matched_abs_residual": max_residual,
        "per_joint": per_joint,
        "unique_skipped_episode_counts": episode_counts,
        "skipped_consecutive_run_lengths_all_frames": all_run_lengths,
        "unique_skipped_consecutive_run_lengths": unique_run_lengths,
        "episode_summary": episode_summary,
        "unique_skipped_frames": unique_rows,
        "attribution": {
            "classification": "DEDUP_SKIPPED_UNIQUE_STATE" if aligned else "UNVERIFIED",
            "evidence": findings,
            "not_an_error": aligned,
            "physical_claim": "NO",
        },
        "notes": [
            "The alignment uses state values only; image hashes were not re-read in this analysis.",
            "A future image-level check can name the exact duplicate pair for each dropped frame.",
        ],
    }
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "residual_analysis.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    lines = [
        "# KIC G1.1 — residual analysis of the 94 states",
        "",
        f"- Raw frames: **{len(raw)}**; native frames: **{len(native_all)}**; episodes: **{len(native_episodes)}**.",
        f"- Native states matched in order: **{payload['native_states_matched_in_order']}**; unmatched: **{payload['native_states_unmatched']}**.",
        f"- Skipped raw frames: **{len(skipped_rows)}** (documented dedup: 586).",
        f"- Skipped with a duplicated state elsewhere: **{len(duplicate_rows)}**.",
        f"- Skipped with a unique state: **{len(unique_rows)}**.",
        f"- Maximum matched absolute residual: **{_format(max_residual, '.3e')}**.",
        "",
        "## Per-joint matched residual",
        "",
        "| Joint | Max | Median | RMSE | P95 | P99 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, stats in per_joint.items():
        s = stats["matched_abs_residual"]
        lines.append(f"| {name} | " + " | ".join(
            _format(s[key], ".3e") for key in ("max", "median", "rmse", "p95", "p99")
        ) + " |")
    lines += [
        "",
        "## Unique skipped states",
        "",
        "| Joint | Signed mean | Signed median | Abs max | Abs P95 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, stats in per_joint.items():
        s = stats["unique_skipped_signed_to_nearest"]
        a = stats["unique_skipped_abs_to_nearest"]
        lines.append(f"| {name} | " + " | ".join(
            _format(value, ".6f") for value in (s["mean"], s["median"], a["max"], a["p95"])
        ) + " |")
    lines += [
        "",
        "## Attribution",
        "",
        f"**{payload['attribution']['classification']}**",
        *findings,
        "",
        "This is a data-lineage result, not a physical validation. The image hashes were",
        "not re-read here; a future image-level check can name the duplicate pair.",
    ]
    (out_dir / "residual_analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out_dir / "residual_analysis.json")
    print(json.dumps({k: payload[k] for k in ("native_states_matched_in_order", "native_states_unmatched", "skipped_raw_frames", "skipped_unique_state_frames", "skipped_duplicate_state_frames", "max_matched_abs_residual")}, indent=2))
    return 0 if aligned else 1


if __name__ == "__main__":
    raise SystemExit(main())
