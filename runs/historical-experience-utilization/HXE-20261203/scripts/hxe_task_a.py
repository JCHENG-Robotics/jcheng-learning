#!/usr/bin/env python3
"""HXE Task A: run the Learning experience pipeline on PiPER X and JCR_MMR_002.

The second source is the authorized own-real PiPER X native dataset (measured
bus-read state). JCR_MMR_002 is a commanded command cache; the comparison uses
range-normalised, dimensionless features and never compares raw joint vectors or
claims physical equivalence.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from jcheng_learning.experience import (
    audit_dataset, build_regression_corpus, discover_candidates, episode_features,
    flag_anomalies, motion_statistics, segment_episode,
)
from jcheng_learning.native.reader import NativeDatasetReader


def run_source(name: str, root: Path, out: Path, k: int = 8) -> dict:
    reader = NativeDatasetReader(root, verify=True)
    audit = audit_dataset(root, verify=False)
    episodes = list(reader.episodes())
    stats = motion_statistics(episodes)
    segments = [s for ep in episodes for s in segment_episode(ep)]
    feats = [episode_features(ep) for ep in episodes]
    anomalies = flag_anomalies(feats)
    primitives = discover_candidates(episodes, segments, k=k)
    corpus_path = out / f"regression_corpus_{name}.json"
    corpus = build_regression_corpus(reader, corpus_path,
                                     selection={e.episode_id: None for e in episodes[:5]},
                                     purpose=f"HXE cross-dataset regression sample ({name})")
    # dimensionless motion features: |dq| / per-dim P1..P99 range, per second
    ranges = []
    for i in range(stats["dims"]):
        a = stats["action"][i]
        ranges.append(max(a["p99"] - a["p1"], 1e-9))
    ranges = np.array(ranges)
    velocities, path_norms, jerks = [], [], []
    for ep in episodes:
        from jcheng_learning.experience.motion import episode_arrays
        action, _state, t = episode_arrays(ep)
        dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.04
        dq = np.abs(np.diff(action, axis=0)) / ranges
        velocities.append(dq / (dt or 0.04))
        path_norms.append(float(dq.sum()))
        if len(dq) > 2:
            jerks.append(float(np.sqrt(np.mean((np.diff(dq, axis=0) / (dt or 0.04)) ** 2))))
    v = np.concatenate(velocities) if velocities else np.zeros((1, len(ranges)))
    result = {
        "source": name,
        "root": str(root),
        "audit": audit,
        "stats": stats,
        "segments": {
            "count": len(segments),
            "per_episode": len(segments) / max(len(episodes), 1),
            "median_duration_s": float(np.median([s.frames for s in segments])) * stats["dt_median_s"],
        },
        "anomalies": {"flagged": sum(1 for a in anomalies if a["flagged"]), "top": sorted(anomalies, key=lambda x: -x["score"])[:5]},
        "primitives": primitives,
        "regression_corpus": corpus,
        "normalized_motion": {
            "velocity_norm_p50": float(np.percentile(v, 50)),
            "velocity_norm_p95": float(np.percentile(v, 95)),
            "velocity_norm_p99": float(np.percentile(v, 99)),
            "path_norm_median": float(np.median(path_norms)) if path_norms else 0.0,
            "jerk_norm_median": float(np.median(jerks)) if jerks else 0.0,
        },
        "task_distribution": {str(e.meta.get("task")): 1 for e in episodes},
    }
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--piper", required=True, type=Path)
    ap.add_argument("--jcr_mmr_002", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--figdir", required=True, type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.figdir.mkdir(parents=True, exist_ok=True)
    piper = run_source("piper_x", args.piper, args.out, k=8)
    jcr_mmr_002 = run_source("jcr_mmr_002_0826", args.jcr_mmr_002, args.out, k=8)
    # actual task distribution (run_source collapses to unique keys above)
    piper_tasks = {}
    for e in NativeDatasetReader(args.piper, verify=False).episodes():
        piper_tasks[e.meta.get("task", "unknown")] = piper_tasks.get(e.meta.get("task", "unknown"), 0) + 1
    jcr_mmr_002_tasks = {}
    for e in NativeDatasetReader(args.jcr_mmr_002, verify=False).episodes():
        jcr_mmr_002_tasks[e.meta.get("task", "unknown")] = jcr_mmr_002_tasks.get(e.meta.get("task", "unknown"), 0) + 1
    piper["task_distribution"] = piper_tasks
    jcr_mmr_002["task_distribution"] = jcr_mmr_002_tasks
    comparison = {
        "schema": "jcheng.hxe.cross-dataset.v1",
        "sources": {"piper_x": piper, "jcr_mmr_002_0826": jcr_mmr_002},
        "comparison": {
            "piper_episodes": piper["audit"]["episodes"]["count"],
            "jcr_mmr_002_episodes": jcr_mmr_002["audit"]["episodes"]["count"],
            "piper_frames": piper["audit"]["episodes"]["frames"],
            "jcr_mmr_002_frames": jcr_mmr_002["audit"]["episodes"]["frames"],
            "piper_dof": piper["audit"]["dof"], "jcr_mmr_002_dof": jcr_mmr_002["audit"]["dof"],
            "piper_truth": piper["audit"]["state"]["truth"],
            "jcr_mmr_002_truth": jcr_mmr_002["audit"]["state"]["truth"],
            "piper_fps": piper["stats"]["dt_median_s"],
            "jcr_mmr_002_fps": jcr_mmr_002["stats"]["dt_median_s"],
            "piper_velocity_norm_p95": piper["normalized_motion"]["velocity_norm_p95"],
            "jcr_mmr_002_velocity_norm_p95": jcr_mmr_002["normalized_motion"]["velocity_norm_p95"],
            "piper_segments_per_episode": piper["segments"]["per_episode"],
            "jcr_mmr_002_segments_per_episode": jcr_mmr_002["segments"]["per_episode"],
            "piper_candidates": len(piper["primitives"]["candidates"]),
            "jcr_mmr_002_candidates": len(jcr_mmr_002["primitives"]["candidates"]),
        },
        "truth": "JCR_MMR_002 state is a command cache; PiPER state is bus-read measured. No raw joint comparison and no physical equivalence claim.",
        "pipeline": "same jcheng_learning.experience API; no global schema change, no new contract",
    }
    (args.out / "cross_dataset_validation.json").write_text(json.dumps(comparison, indent=2, default=str) + "\n")
    print(json.dumps(comparison["comparison"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
