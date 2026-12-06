#!/usr/bin/env python3
"""OCU-B01: cross-episode retrieval vs no-history on the native PiPER dataset.

Pre-registered protocol (frozen before the test run):

- dataset: ``own-real-piper_x-20261129-000004`` (51 episodes, measured bus read);
- split: episode-grouped 70/15/15, split seed 20261206, frames never split;
- k selected on the validation split only from {1, 3, 5, 9}, minimising the
  mean arm MAE over horizons 1 and 8;
- test evaluated once with the frozen k, over three independent 80% training
  subsamples (seeds 0, 1, 2), horizon 1 and 8, query stride 5;
- baselines: zero-order hold (carry the current command) and train mean action;
- uncertainty: episode bootstrap (10,000 draws) on paired per-episode deltas;
- data-scale sensitivity: 10/20/all training episodes, seed 0;
- robustness: one time-block split (5 episodes per block), same frozen k.

No failure or phase labels are used; those hypotheses are NOT_READY.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from jcheng_learning.experience.retrieval import (
    bootstrap_episode_ci,
    evaluate,
    paired_episode_delta,
)
from jcheng_learning.experience.splits import build_manifest, write_manifest

K_GRID = (1, 3, 5, 9)
HORIZONS = (1, 8)
RUN_SEEDS = (0, 1, 2)
SPLIT_SEED = 20261206
QUERY_STRIDE = 5
INDEX_STRIDE = 2
TRAIN_FRACTION = 0.8


def _summary(results):
    rows = []
    for seed, payload in results.items():
        for horizon, evaluation in payload.items():
            rows.append(
                {
                    "seed": seed,
                    "horizon": horizon,
                    "retrieval_arm_mae_rad": evaluation["aggregate"]["retrieval_arm_mae_rad"],
                    "zoh_arm_mae_rad": evaluation["aggregate"]["zoh_arm_mae_rad"],
                    "mean_arm_mae_rad": evaluation["aggregate"]["mean_arm_mae_rad"],
                    "retrieval_gripper_mae_m": evaluation["aggregate"]["retrieval_gripper_mae_m"],
                    "zoh_gripper_mae_m": evaluation["aggregate"]["zoh_gripper_mae_m"],
                    "train_episodes": evaluation["train_episodes"],
                }
            )
    return rows


def _aggregate(rows, field):
    values = [row[field] for row in rows]
    return {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--split-seed", type=int, default=SPLIT_SEED)
    args = parser.parse_args(argv)
    root = Path(args.dataset)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    episode_manifest = build_manifest(root, mode="episode", seed=args.split_seed)
    time_manifest = build_manifest(root, mode="time_block", seed=args.split_seed, block_size=5)
    write_manifest(episode_manifest, out / "split-episode.json")
    write_manifest(time_manifest, out / "split-time-block.json")
    train = episode_manifest["splits"]["train"]
    validation = episode_manifest["splits"]["validation"]
    test = episode_manifest["splits"]["test"]

    protocol = {
        "protocol_id": "OCU-B01",
        "question": "Does cross-episode state retrieval beat zero-order hold for future action prediction?",
        "dataset_id": root.name,
        "dataset_fingerprint": episode_manifest["dataset_fingerprint"],
        "split_seed": args.split_seed,
        "split": episode_manifest["splits"],
        "k_grid": list(K_GRID),
        "horizons": list(HORIZONS),
        "query_stride": QUERY_STRIDE,
        "index_stride": INDEX_STRIDE,
        "run_seeds": list(RUN_SEEDS),
        "train_fraction": TRAIN_FRACTION,
        "primary_metric": "arm_mae_rad (joints 1-6), mean over test episodes",
        "success_criterion": "retrieval arm MAE lower than ZOH with a paired episode 95% CI excluding 0",
        "frozen_at": datetime.now(timezone.utc).isoformat(),
        "status": "pre_registered",
    }
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Validation only for k.
    validation_table = []
    for k in K_GRID:
        for horizon in HORIZONS:
            evaluation = evaluate(
                root,
                train_ids=train,
                test_ids=validation,
                k=k,
                horizon=horizon,
                stride=INDEX_STRIDE,
                query_stride=QUERY_STRIDE,
            )
            validation_table.append(
                {
                    "k": k,
                    "horizon": horizon,
                    "arm_mae_rad": evaluation["aggregate"]["retrieval_arm_mae_rad"],
                    "zoh_arm_mae_rad": evaluation["aggregate"]["zoh_arm_mae_rad"],
                }
            )
    scores = {}
    for k in K_GRID:
        rows = [row for row in validation_table if row["k"] == k]
        scores[k] = float(np.mean([row["arm_mae_rad"] for row in rows]))
    frozen_k = min(scores, key=scores.get)

    # Final test: three training subsamples, frozen k.
    test_results: dict[int, dict[int, dict]] = {}
    for seed in RUN_SEEDS:
        rng = np.random.default_rng(seed)
        count = max(1, int(round(len(train) * TRAIN_FRACTION)))
        selected = sorted(rng.choice(train, size=count, replace=False).tolist())
        test_results[seed] = {}
        for horizon in HORIZONS:
            test_results[seed][horizon] = evaluate(
                root,
                train_ids=selected,
                test_ids=test,
                k=frozen_k,
                horizon=horizon,
                stride=INDEX_STRIDE,
                query_stride=QUERY_STRIDE,
            )
    rows = _summary(test_results)

    paired = {}
    for horizon in HORIZONS:
        retrieval_episodes = {
            episode: row
            for episode, row in test_results[0][horizon]["per_episode"].items()
        }
        zoh_episodes = {
            episode: {"arm": row["zoh_arm_mae_rad"], "grip": row["zoh_gripper_mae_m"]}
            for episode, row in test_results[0][horizon]["per_episode"].items()
        }
        retrieval_for_delta = {
            episode: {"arm": row["retrieval_arm_mae_rad"], "grip": row["retrieval_gripper_mae_m"]}
            for episode, row in retrieval_episodes.items()
        }
        paired[str(horizon)] = {
            "arm": paired_episode_delta(retrieval_for_delta, zoh_episodes, field="arm", seed=0),
            "gripper": paired_episode_delta(retrieval_for_delta, zoh_episodes, field="grip", seed=0),
        }

    # Data-scale sensitivity at the frozen k, seed 0, same test split.
    scale = {}
    for size in (10, 20, len(train)):
        selected = train[:size]
        scale[size] = {}
        for horizon in HORIZONS:
            scale[size][horizon] = evaluate(
                root,
                train_ids=selected,
                test_ids=test,
                k=frozen_k,
                horizon=horizon,
                stride=INDEX_STRIDE,
                query_stride=QUERY_STRIDE,
            )["aggregate"]

    # Time-block robustness: train/test from the block split, frozen k.
    block = {}
    for horizon in HORIZONS:
        block[horizon] = evaluate(
            root,
            train_ids=time_manifest["splits"]["train"],
            test_ids=time_manifest["splits"]["test"],
            k=frozen_k,
            horizon=horizon,
            stride=INDEX_STRIDE,
            query_stride=QUERY_STRIDE,
        )["aggregate"]

    results = {
        "protocol_id": "OCU-B01",
        "dataset_id": root.name,
        "dataset_fingerprint": episode_manifest["dataset_fingerprint"],
        "split_manifest_hash": episode_manifest["manifest_hash"],
        "frozen_k": frozen_k,
        "validation": {"table": validation_table, "mean_by_k": {str(k): v for k, v in scores.items()}},
        "test": {
            "runs": rows,
            "mean_over_seeds": {
                str(horizon): {
                    field: _aggregate([row for row in rows if row["horizon"] == horizon], field)
                    for field in (
                        "retrieval_arm_mae_rad",
                        "zoh_arm_mae_rad",
                        "mean_arm_mae_rad",
                        "retrieval_gripper_mae_m",
                        "zoh_gripper_mae_m",
                    )
                }
                for horizon in HORIZONS
            },
            "paired_seed0": paired,
            "episodes": {
                "train": len(train),
                "validation": len(validation),
                "test": len(test),
            },
        },
        "data_scale": {
            str(size): {str(horizon): payload for horizon, payload in horizons.items()}
            for size, horizons in scale.items()
        },
        "time_block_split": {
            "manifest_hash": time_manifest["manifest_hash"],
            "counts": time_manifest["counts"],
            "aggregates": {str(horizon): payload for horizon, payload in block.items()},
        },
        "not_ready": {
            "failure_prediction": "no failure labels or outcome labels in the shipped native dataset",
            "phase_recognition": "no phase labels on disk; labels.jsonl is absent",
            "cross_device_transfer": "only one device (piper_x) and one operator session are present locally",
        },
        "limitations": [
            "One operator session and one scene; no session- or scene-held-out split exists.",
            "Action prediction is not task success, grasp success or real-robot performance.",
            "The retrieval index uses commanded action, not measured next state.",
            "Episode bootstrap treats episodes as exchangeable; the split is not random over sessions.",
        ],
    }
    (out / "results.json").write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    lines = [
        "# OCU-B01 — cross-episode retrieval",
        "",
        f"- dataset: `{root.name}`",
        f"- frozen k: {frozen_k}",
        f"- split: {len(train)} train / {len(validation)} validation / {len(test)} test episodes",
        "",
        "## Test (mean over seeds 0-2)",
        "",
        "| horizon | retrieval arm MAE (rad) | ZOH arm MAE (rad) | train mean (rad) |",
        "|---:|---:|---:|---:|",
    ]
    for horizon in HORIZONS:
        subset = [row for row in rows if row["horizon"] == horizon]
        lines.append(
            f"| {horizon} | {_aggregate(subset, 'retrieval_arm_mae_rad')['mean']:.4f} "
            f"± {_aggregate(subset, 'retrieval_arm_mae_rad')['std']:.4f} | "
            f"{_aggregate(subset, 'zoh_arm_mae_rad')['mean']:.4f} ± "
            f"{_aggregate(subset, 'zoh_arm_mae_rad')['std']:.4f} | "
            f"{_aggregate(subset, 'mean_arm_mae_rad')['mean']:.4f} |"
        )
    lines += ["", "## Paired delta (retrieval - ZOH, seed 0, episode bootstrap)", ""]
    for horizon in HORIZONS:
        delta = paired[str(horizon)]["arm"]
        lines.append(
            f"- h{horizon}: {delta['mean']:+.4f} rad, 95% CI "
            f"[{delta['ci95_low']:+.4f}, {delta['ci95_high']:+.4f}], episodes={delta['episodes']}"
        )
    lines += ["", "## NOT_READY", ""]
    for key, reason in results["not_ready"].items():
        lines.append(f"- `{key}`: {reason}")
    lines += ["", "## Limitations", ""]
    for item in results["limitations"]:
        lines.append(f"- {item}")
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"frozen k={frozen_k}; test rows={len(rows)}; wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
