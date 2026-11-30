"""Offline shadow-rollout diagnostics for an M2 checkpoint.

The checkpoint predicts absolute joint positions (rad) and a gripper position
(metres). This module replays one recorded episode and reports how the action
error evolves when the prediction is used as the next state.

Two modes, both shadow-only:

- ``feedback``: at every step the policy sees the recorded camera frames but
  the *predicted* state from the previous step. The first predicted action is
  compared with the recorded action, then fed back as the next state. This
  measures self-conditioning and drift.
- ``chunked``: at every chunk boundary the policy sees the recorded state and
  frames, and the whole predicted chunk is compared with the recorded chunk
  (open loop inside the chunk, re-anchored at the boundary). This is the
  horizon curve a real chunked controller would see before re-planning.

There is no plant: camera frames are recorded, contact and dynamics are not
simulated, and nothing runs on the robot. These numbers are diagnostics under
``docs/m2/DIAGNOSTICS.md``, not the frozen EVAL.md metric, not a success rate
and not acceptance.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .errors import DatasetError, DependencyError, UsageError
from .evaluate import (
    SPLITS,
    _rename_cameras,
    _source_class,
    _tool_block,
    frame_error_stats,
)
from .io.hashing import file_sha256

ROLLOUT_MODES = ("feedback", "chunked")

_ROLLOUT_LIMITATIONS = [
    "Shadow rollout only: camera frames are recorded and replayed; the predicted "
    "action is fed back as the next state, but there is no plant, contact model or "
    "closed loop with the robot.",
    "The state error includes one control step of natural motion, because the "
    "recorded state advances between frames.",
    "Action error is measured against recorded actions; this is not a success "
    "rate, not closed-loop control and not a hardware result.",
    "The gripper dimension is in metres and the six joint dimensions are in "
    "radians; the aggregate mixes units.",
    "This diagnostic is not part of the frozen docs/m2/EVAL.md protocol and is "
    "not acceptance; formal evaluation stays in jcheng-benchmark.",
]


def _rollout_limitations(
    source_class: str | None, *, split: str = "held_out"
) -> list[str]:
    items: list[str] = []
    if source_class == "synthetic":
        items.append(
            "Synthetic training dataset; this is a pipeline rehearsal, not a useful policy."
        )
    elif source_class:
        items.append(
            f"Source class {source_class}; this JSON is a learning diagnostic, not "
            "acceptance. Formal evaluation stays in jcheng-benchmark."
        )
    else:
        items.append("Source class unknown; do not present this as a policy result.")
    if split == "train":
        items.append(
            "Training-split frames are an overfitting control, not an evaluation "
            "under docs/m2/EVAL.md."
        )
    return items + _ROLLOUT_LIMITATIONS


def _normalize_modes(modes: str | Sequence[str]) -> tuple[str, ...]:
    if isinstance(modes, str):
        if modes == "both":
            return ROLLOUT_MODES
        requested: tuple[str, ...] = (modes,)
    else:
        requested = tuple(modes)
    if not requested:
        raise UsageError("at least one rollout mode is required")
    for mode in requested:
        if mode not in ROLLOUT_MODES:
            raise UsageError(f"unknown rollout mode: {mode}")
    return tuple(dict.fromkeys(requested))


def _window_means(values: Sequence[float], buckets: int = 10) -> list[dict[str, Any]]:
    values = [float(value) for value in values]
    if not values:
        return []
    size = max(1, int(np.ceil(len(values) / buckets)))
    windows: list[dict[str, Any]] = []
    for start in range(0, len(values), size):
        window = values[start : start + size]
        windows.append(
            {
                "start": start,
                "end": start + len(window) - 1,
                "mae": float(np.mean(window)),
            }
        )
    return windows


def _curve_stats(values: Sequence[float]) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        raise UsageError("cannot summarize an empty curve")
    edge = min(10, array.size)
    first = float(array[:edge].mean())
    last = float(array[-edge:].mean())
    return {
        "steps": int(array.size),
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "p95": float(np.percentile(array, 95)),
        "max": float(array.max()),
        "first_step": float(array[0]),
        "first_10_mean": first,
        "last_10_mean": last,
        "last_to_first_ratio": float(last / first) if first > 0 else None,
        "windows": _window_means(array),
    }


def _infer_chunk(
    preprocess: Any,
    policy: Any,
    postprocess: Any,
    torch: Any,
    sample: dict[str, Any],
) -> np.ndarray:
    infer = {
        key: value
        for key, value in sample.items()
        if key not in ("action", "action_is_pad")
    }
    batch = preprocess(infer)
    with torch.inference_mode():
        prediction = postprocess(policy.predict_action_chunk(batch))
    if prediction.ndim == 3:
        prediction = prediction[0]
    return prediction.detach().float().cpu().numpy()


def rollout_checkpoint(
    *,
    checkpoint: Path,
    dataset_root: Path,
    out: Path,
    modes: str | Sequence[str] = "both",
    split: str = "held_out",
    seed: int = 0,
    max_steps: int | None = None,
    jsonl_out: Path | None = None,
) -> dict[str, Any]:
    selected = _normalize_modes(modes)
    if split not in SPLITS:
        raise UsageError(f"unknown split: {split}")
    if max_steps is not None and max_steps < 1:
        raise UsageError("max_steps must be positive")
    try:
        import torch
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    except ImportError as exc:  # pragma: no cover - compat env
        raise DependencyError("lerobot[dataset,smolvla] and torch are required") from exc
    if not torch.cuda.is_available():
        raise DependencyError("CUDA is not available")
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    info = json.loads(
        (Path(dataset_root) / "meta" / "info.json").read_text(encoding="utf-8")
    )
    fps = int(info["fps"])
    policy = SmolVLAPolicy.from_pretrained(str(checkpoint)).to("cuda").eval()
    chunk = int(policy.config.chunk_size)
    preprocess, postprocess = make_pre_post_processors(
        policy.config,
        str(checkpoint),
        preprocessor_overrides={"device_processor": {"device": "cuda"}},
    )
    dataset = LeRobotDataset(
        "local/m2-rollout",
        root=Path(dataset_root),
        delta_timestamps={"action": [i / fps for i in range(chunk)]},
    )
    camera_count = len(
        [key for key in info["features"] if key.startswith("observation.images.")]
    )
    total = len(dataset)
    if max_steps is not None:
        total = min(total, max_steps)
    if total < 1:
        raise DatasetError("dataset has no frames")
    checkpoint_sha = (
        "sha256:" + file_sha256(Path(checkpoint) / "model.safetensors")
        if (Path(checkpoint) / "model.safetensors").is_file()
        else None
    )
    dataset_info_sha = "sha256:" + file_sha256(Path(dataset_root) / "meta" / "info.json")
    rows: list[dict[str, Any]] = []

    feedback_metrics: dict[str, Any] | None = None
    if "feedback" in selected:
        state: np.ndarray | None = None
        state_dtype = None
        error_curve: list[float] = []
        state_curve: list[float] = []
        rmse_curve: list[float] = []
        dim_maes: list[list[float]] = []
        stopped_at: int | None = None
        stop_reason: str | None = None
        for step in range(total):
            sample = _rename_cameras(dict(dataset[step]), camera_count)
            truth_chunk = np.asarray(sample.pop("action"), dtype=np.float32)
            sample.pop("action_is_pad", None)
            state_tensor = sample["observation.state"]
            if state_dtype is None:
                state_dtype = state_tensor.dtype
            recorded_state = np.asarray(state_tensor, dtype=np.float32)
            if state is None:
                state = recorded_state.copy()
            state_error = float(np.abs(state - recorded_state).mean())
            sample["observation.state"] = torch.as_tensor(state, dtype=state_dtype)
            prediction = _infer_chunk(preprocess, policy, postprocess, torch, sample)
            try:
                stats = frame_error_stats(prediction[0], truth_chunk[0])
            except DatasetError as exc:
                stopped_at = step
                stop_reason = str(exc)
                break
            error_curve.append(stats["action_mae"])
            rmse_curve.append(stats["action_rmse"])
            state_curve.append(state_error)
            dim_maes.append(stats["dim_mae"])
            rows.append(
                {
                    "schema": "jcheng.m2.rollout.sample.v1",
                    "mode": "feedback",
                    "step": step,
                    "step_in_chunk": step % chunk,
                    "action_mae_rad": stats["action_mae"],
                    "action_rmse_rad": stats["action_rmse"],
                    "state_error_mae_rad": state_error,
                    "checkpoint_sha256": checkpoint_sha,
                    "dataset_info_sha256": dataset_info_sha,
                }
            )
            state = np.asarray(prediction[0], dtype=np.float32).copy()
        if not error_curve:
            raise DatasetError("feedback rollout produced no finite step")
        summary = _curve_stats(error_curve)
        summary.update(
            {
                "action_mae": float(np.mean(error_curve)),
                "action_rmse": float(np.mean(rmse_curve)),
                "per_dim_mae": [float(v) for v in np.mean(dim_maes, axis=0)],
                "state_error_mae": float(np.mean(state_curve)),
                "error_by_step": error_curve,
                "state_error_by_step": state_curve,
                "stopped_at": stopped_at,
                "stop_reason": stop_reason,
            }
        )
        feedback_metrics = summary

    chunked_metrics: dict[str, Any] | None = None
    if "chunked" in selected:
        step_values: list[list[float]] = [[] for _ in range(chunk)]
        dim_valid: list[list[float]] = []
        rmse_valid: list[float] = []
        abs_sum_valid = abs_count_valid = 0.0
        valid_steps = 0
        for start in range(0, total, chunk):
            sample = _rename_cameras(dict(dataset[start]), camera_count)
            truth = np.asarray(sample.pop("action"), dtype=np.float32)
            pad = sample.pop("action_is_pad", None)
            prediction = _infer_chunk(preprocess, policy, postprocess, torch, sample)
            window = min(chunk, total - start)
            pad_window = None if pad is None else np.asarray(pad, dtype=bool)[:window]
            stats = frame_error_stats(
                prediction[:window], truth[:window], pad_window
            )
            abs_sum_valid += stats["abs_sum_valid"]
            abs_count_valid += stats["abs_count_valid"]
            rmse_valid.append(stats["action_rmse_valid"])
            dim_valid.append(stats["dim_mae_valid"])
            valid_steps += stats["valid_steps"]
            for offset in range(window):
                if not stats["valid_mask"][offset]:
                    continue
                step_values[offset].append(stats["step_mae"][offset])
                rows.append(
                    {
                        "schema": "jcheng.m2.rollout.sample.v1",
                        "mode": "chunked",
                        "chunk": start // chunk,
                        "step": start + offset,
                        "step_in_chunk": offset,
                        "action_mae_rad": stats["step_mae"][offset],
                        "checkpoint_sha256": checkpoint_sha,
                        "dataset_info_sha256": dataset_info_sha,
                    }
                )
        by_step = [
            float(np.mean(values)) if values else None for values in step_values
        ]
        chunked_metrics = {
            "chunks": int(np.ceil(total / chunk)),
            "steps": total,
            "valid_steps": valid_steps,
            "action_mae": abs_sum_valid / abs_count_valid,
            "action_rmse": float(np.mean(rmse_valid)),
            "per_dim_mae": [float(v) for v in np.mean(dim_valid, axis=0)],
            "first_action_mae": by_step[0],
            "error_by_chunk_step": by_step,
            "count_by_chunk_step": [len(values) for values in step_values],
        }

    source_class = _source_class(Path(dataset_root))
    payload: dict[str, Any] = {
        "schema": "jcheng.m2.rollout.v1",
        "date": datetime.now(timezone.utc).isoformat(),
        "tool": _tool_block(),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": checkpoint_sha,
        "seed": seed,
        "dataset": {
            "root": str(dataset_root),
            "info_sha256": file_sha256(Path(dataset_root) / "meta" / "info.json"),
            "features": sorted(info["features"]),
            "fps": fps,
            "episodes": info.get("total_episodes"),
            "frames": info.get("total_frames"),
            "source_class": source_class,
            "split": split,
            "steps_evaluated": total,
        },
        "protocol": {
            "kind": "shadow_rollout",
            "modes": list(selected),
            "replan_every": 1,
            "chunk_size": chunk,
            "state_feedback": (
                "feedback feeds the predicted first action back as the next state"
            ),
            "vision": "recorded frames only; there is no plant",
            "anchor": (
                "chunked re-anchors to the recorded state at every chunk boundary"
            ),
        },
        "metrics": {
            "feedback": feedback_metrics,
            "chunked": chunked_metrics,
        },
        "limitations": _rollout_limitations(source_class, split=split),
    }
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if jsonl_out is not None:
        jsonl_out = Path(jsonl_out)
        jsonl_out.parent.mkdir(parents=True, exist_ok=True)
        with jsonl_out.open("w", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
        payload["samples_jsonl"] = str(jsonl_out)
    return payload


def rollout_command(args: argparse.Namespace) -> int:
    payload = rollout_checkpoint(
        checkpoint=Path(args.checkpoint),
        dataset_root=Path(args.dataset),
        out=Path(args.out),
        modes=args.modes,
        split=args.split,
        seed=args.seed,
        max_steps=args.max_steps,
        jsonl_out=Path(args.jsonl) if args.jsonl else None,
    )
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def main(argv: list[str] | None = None) -> int:
    """Standalone entry point (``python -m jcheng_learning.rollout``)."""
    from .evaluate import build_parser, parse_args

    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        build_parser().parse_args(["rollout", "--help"])
    parsed = parse_args(args if args and args[0] == "rollout" else ["rollout", *args])
    try:
        return rollout_command(parsed)
    except (DatasetError, DependencyError, UsageError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return exc.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
