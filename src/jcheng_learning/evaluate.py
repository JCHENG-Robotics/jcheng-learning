"""Offline action-error evaluation for M2 checkpoints.

Two harnesses live here:

- Teacher-forced action error (default, the frozen ``docs/m2/EVAL.md`` v1
  metric): predict an action chunk for one frame and compare it with the
  recorded chunk.
- CLI routing for the shadow-rollout diagnostics implemented in
  ``rollout.py``.

A teacher-forced run on training-split frames is an overfitting control, not
an evaluation under EVAL.md. Neither harness is closed-loop control, a success
rate, an acceptance verdict or a hardware claim.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .errors import DatasetError, DependencyError, UsageError
from .io.hashing import file_sha256
from .version import __version__

SPLITS = ("held_out", "train")
SAMPLE_MODES = ("sequential", "uniform")
EVAL_CONTRACT = "unit-consistent-v1"
UNIT_METRIC_KEYS = {"rad": "joint", "m": "gripper"}


def parse_action_units(text: str) -> tuple[str, ...]:
    """Parse a comma-separated per-dimension unit list with explicit schema."""
    units = tuple(item.strip() for item in text.split(","))
    if not units or any(not item for item in units):
        raise UsageError("--action-units must be a non-empty comma-separated list")
    for item in units:
        if not item.replace("_", "").isalpha():
            raise UsageError(f"invalid unit token: {item!r}")
    return units


def _parse_action_names(text: str) -> tuple[str, ...]:
    names = tuple(item.strip() for item in text.split(","))
    if not names or any(not item for item in names):
        raise UsageError("--action-names must be a non-empty comma-separated list")
    return names


def action_schema(
    *,
    action_dim: int,
    features: dict[str, Any],
    units: tuple[str, ...] | None,
    names: tuple[str, ...] | None,
) -> tuple[tuple[str, ...], tuple[str, ...]] | None:
    """Resolve the action dimension names and physical units.

    Names come from the LeRobot metadata when present. Units are never
    inferred: the caller must pass them explicitly, otherwise the legacy
    mixed-unit output is emitted unchanged and unit-consistent metrics are
    omitted.
    """
    if units is None and names is None:
        return None
    if units is None or names is None:
        raise UsageError("--action-units and --action-names must be passed together")
    if len(units) != action_dim or len(names) != action_dim:
        raise UsageError(
            f"action schema length {len(units)}/{len(names)} does not match action_dim {action_dim}"
        )
    meta_names = features.get("action", {}).get("names")
    if meta_names and tuple(meta_names) != tuple(names):
        raise UsageError("--action-names does not match the dataset action names")
    return tuple(names), tuple(units)


def _version(name: str) -> str:
    try:
        import importlib.metadata

        return importlib.metadata.version(name)
    except Exception:
        return "unknown"


def _tool_block() -> dict[str, str]:
    return {
        "jcheng_learning": __version__,
        "lerobot": _version("lerobot"),
        "torch": _version("torch"),
        "python": sys.version.split()[0],
    }


def _source_class(val_root: Path) -> str | None:
    provenance = Path(val_root) / "jcheng" / "provenance.json"
    if not provenance.is_file():
        return None
    try:
        payload = json.loads(provenance.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    value = payload.get("source_class")
    return str(value) if value else None


def _limitations(source_class: str | None, *, split: str = "held_out") -> list[str]:
    items = [
        "Teacher-forced offline action error; not closed-loop control.",
        "No success rate, no hardware and no safety claim.",
    ]
    if split == "train":
        items.append(
            "Training-split frames are an overfitting control, not an evaluation "
            "under docs/m2/EVAL.md."
        )
    if source_class == "synthetic":
        items.append(
            "Synthetic training dataset; this is a pipeline rehearsal, not a useful policy."
        )
    elif source_class:
        items.append(
            f"Source class {source_class}; this JSON is a learning record, not "
            "acceptance. Formal evaluation stays in jcheng-benchmark."
        )
    else:
        items.append("Source class unknown; do not present this as a policy result.")
    return items


def _rename_cameras(sample: dict[str, Any], count: int) -> dict[str, Any]:
    result = dict(sample)
    image_keys = sorted(
        key for key in result if key.startswith("observation.images.")
    )
    for index, key in enumerate(image_keys[:count]):
        result[f"observation.images.camera{index + 1}"] = result.pop(key)
    return result


def _select_indices(length: int, samples: int, mode: str, seed: int) -> list[int]:
    """Choose frame indices for an evaluation pass.

    ``sequential`` keeps the historical behaviour (frames 0..n-1) so a rerun of
    a recorded evaluation reproduces the same sample order. ``uniform`` draws a
    seeded, sorted, without-replacement subset across the whole split.
    """
    if samples < 1:
        raise UsageError("samples must be positive")
    if length < 1:
        raise DatasetError("dataset has no frames")
    total = min(samples, length)
    if mode == "sequential":
        return list(range(total))
    if mode == "uniform":
        rng = np.random.default_rng(seed)
        chosen = rng.choice(length, size=total, replace=False)
        return sorted(int(index) for index in chosen)
    raise UsageError(f"unknown sample mode: {mode}")


def frame_error_stats(
    prediction: Any,
    truth: Any,
    pad: Any | None = None,
    *,
    action_names: tuple[str, ...] | None = None,
    action_units: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Compare a predicted action window with the recorded window.

    ``pad`` marks steps that LeRobot clamped to an episode boundary. Padded
    steps stay in the legacy ``action_mae`` / ``action_rmse`` numbers so a
    rerun matches the frozen EVAL.md v1 record, and are excluded from the
    ``*_valid`` variants used by the diagnostics.
    """
    prediction = np.asarray(prediction, dtype=np.float32)
    truth = np.asarray(truth, dtype=np.float32)
    if prediction.ndim == 1:
        prediction = prediction.reshape(1, -1)
    if truth.ndim == 1:
        truth = truth.reshape(1, -1)
    if prediction.ndim != 2 or truth.ndim != 2:
        raise DatasetError("prediction and truth must be step x dim arrays")
    if prediction.shape[1] != truth.shape[1]:
        raise DatasetError(
            f"action dimension mismatch: prediction {prediction.shape[1]} "
            f"vs truth {truth.shape[1]}"
        )
    steps = min(prediction.shape[0], truth.shape[0])
    if steps < 1:
        raise DatasetError("empty action window")
    if not np.isfinite(prediction).all() or not np.isfinite(truth).all():
        raise DatasetError("non-finite action values in the comparison window")
    error = prediction[:steps] - truth[:steps]
    abs_error = np.abs(error)
    if pad is None:
        valid = np.ones(steps, dtype=bool)
    else:
        mask = np.asarray(pad, dtype=bool).reshape(-1)[:steps]
        valid = np.ones(steps, dtype=bool)
        valid[: mask.size] = ~mask
    if not valid.any():
        raise DatasetError("action window has no unpadded step")
    step_mae = abs_error.mean(axis=1)
    squared = error**2
    stats = {
        "steps": steps,
        "action_mae": float(abs_error.mean()),
        "action_rmse": float(np.sqrt((error**2).mean())),
        "action_mae_valid": float(abs_error[valid].mean()),
        "action_rmse_valid": float(np.sqrt((error[valid] ** 2).mean())),
        "abs_sum": float(abs_error.astype(np.float64).sum()),
        "abs_count": int(abs_error.size),
        "abs_sum_valid": float(abs_error[valid].astype(np.float64).sum()),
        "abs_count_valid": int(abs_error[valid].size),
        "valid_steps": int(valid.sum()),
        "padded_steps": int(steps - valid.sum()),
        "valid_mask": valid.tolist(),
        "step_mae": step_mae.tolist(),
        "step_mae_valid": [
            float(value) if keep else None
            for value, keep in zip(step_mae.tolist(), valid.tolist())
        ],
        "dim_mae": abs_error.mean(axis=0).tolist(),
        "dim_mae_valid": abs_error[valid].mean(axis=0).tolist(),
    }
    if action_names is not None and action_units is not None:
        if len(action_names) != abs_error.shape[1] or len(action_units) != abs_error.shape[1]:
            raise DatasetError("action schema does not match the action dimension")
        stats["action_names"] = list(action_names)
        stats["action_units"] = list(action_units)
        stats["dim_rmse"] = [
            float(np.sqrt(np.mean(squared[:, dim]))) for dim in range(abs_error.shape[1])
        ]
        stats["dim_rmse_valid"] = [
            float(np.sqrt(np.mean(squared[valid][:, dim]))) for dim in range(abs_error.shape[1])
        ]
        unit_metrics: dict[str, dict[str, float]] = {}
        for unit in sorted(set(action_units)):
            dims = [i for i, value in enumerate(action_units) if value == unit]
            unit_metrics[unit] = {
                "mae": float(abs_error[:, dims].mean()),
                "rmse": float(np.sqrt(np.mean(squared[:, dims]))),
                "mae_valid": float(abs_error[valid][:, dims].mean()),
                "rmse_valid": float(np.sqrt(np.mean(squared[valid][:, dims]))),
                "dimensions": dims,
            }
        stats["unit_metrics"] = unit_metrics
        stats["signed_error"] = error.tolist()
        stats["abs_error"] = abs_error.tolist()
        stats["squared_error"] = squared.tolist()
    return stats


def evaluate_checkpoint(
    *,
    checkpoint: Path,
    val_root: Path,
    out: Path,
    samples: int = 10,
    seed: int = 0,
    split: str = "held_out",
    sample_mode: str = "sequential",
    jsonl_out: Path | None = None,
    action_units: tuple[str, ...] | None = None,
    action_names: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    if split not in SPLITS:
        raise UsageError(f"unknown split: {split}")
    if sample_mode not in SAMPLE_MODES:
        raise UsageError(f"unknown sample mode: {sample_mode}")
    if samples < 1:
        raise UsageError("samples must be positive")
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
    info = json.loads((Path(val_root) / "meta" / "info.json").read_text(encoding="utf-8"))
    fps = int(info["fps"])
    policy = SmolVLAPolicy.from_pretrained(str(checkpoint)).to("cuda").eval()
    chunk = int(policy.config.chunk_size)
    preprocess, postprocess = make_pre_post_processors(
        policy.config,
        str(checkpoint),
        preprocessor_overrides={"device_processor": {"device": "cuda"}},
    )
    dataset = LeRobotDataset(
        "local/m2-val",
        root=Path(val_root),
        delta_timestamps={"action": [i / fps for i in range(chunk)]},
    )
    camera_count = len(
        [key for key in info["features"] if key.startswith("observation.images.")]
    )
    schema = None
    if action_units is not None or action_names is not None:
        shape = info["features"].get("action", {}).get("shape")
        if not shape:
            raise UsageError(
                "unit-consistent evaluation requires the dataset action shape"
            )
        schema = action_schema(
            action_dim=int(shape[0]),
            features=info["features"],
            units=action_units,
            names=action_names,
        )
    unit_abs_sum: dict[str, float] = {}
    unit_abs_count: dict[str, int] = {}
    unit_sq_sum: dict[str, float] = {}
    unit_sq_count: dict[str, int] = {}
    unit_abs_sum_valid: dict[str, float] = {}
    unit_abs_count_valid: dict[str, int] = {}
    unit_sq_sum_valid: dict[str, float] = {}
    unit_sq_count_valid: dict[str, int] = {}
    per_dim_sq: list[list[float]] = []
    per_dim_sq_valid: list[list[float]] = []
    indices = _select_indices(len(dataset), samples, sample_mode, seed)
    rmse_frames: list[float] = []
    rmse_valid_frames: list[float] = []
    per_dim: list[list[float]] = []
    per_dim_valid: list[list[float]] = []
    step_values: list[list[float]] = [[] for _ in range(chunk)]
    first_step_values: list[float] = []
    abs_sum = abs_count = 0.0
    abs_sum_valid = abs_count_valid = 0.0
    samples_rows: list[dict[str, Any]] = []
    checkpoint_sha = (
        "sha256:" + file_sha256(Path(checkpoint) / "model.safetensors")
        if (Path(checkpoint) / "model.safetensors").is_file()
        else None
    )
    dataset_info_sha = "sha256:" + file_sha256(Path(val_root) / "meta" / "info.json")
    for position, index in enumerate(indices):
        sample = _rename_cameras(dict(dataset[index]), camera_count)
        episode_index = sample.get("episode_index")
        frame_index = sample.get("frame_index")
        ground_truth = sample.pop("action")
        pad = sample.pop("action_is_pad", None)
        batch = preprocess(sample)
        with torch.inference_mode():
            prediction = postprocess(policy.predict_action_chunk(batch))
        if prediction.ndim == 3:
            prediction = prediction[0]
        prediction = prediction.detach().float().cpu().numpy()
        stats = frame_error_stats(
            prediction,
            ground_truth,
            pad,
            action_names=schema[0] if schema else None,
            action_units=schema[1] if schema else None,
        )
        if not stats["valid_mask"][0]:
            raise DatasetError(
                "chunk step 0 is padded; the first-step metric is undefined"
            )
        first_step_values.append(float(stats["step_mae"][0]))
        abs_sum += stats["abs_sum"]
        abs_count += stats["abs_count"]
        abs_sum_valid += stats["abs_sum_valid"]
        abs_count_valid += stats["abs_count_valid"]
        rmse_frames.append(stats["action_rmse"])
        rmse_valid_frames.append(stats["action_rmse_valid"])
        if not per_dim:
            per_dim = [[] for _ in stats["dim_mae"]]
            per_dim_valid = [[] for _ in stats["dim_mae_valid"]]
        for dim, value in enumerate(stats["dim_mae"]):
            per_dim[dim].append(value)
        for dim, value in enumerate(stats["dim_mae_valid"]):
            per_dim_valid[dim].append(value)
        for step, value in enumerate(stats["step_mae"]):
            if stats["valid_mask"][step]:
                step_values[step].append(value)
        row: dict[str, Any] = {
            "schema": "jcheng.m2.eval.sample.v1",
            "sample_id": f"seed{seed}-sample{position:04d}",
            "sample_index": int(index),
            "episode_index": None if episode_index is None else int(episode_index),
            "frame_index": None if frame_index is None else int(frame_index),
            "split": split,
            "sample_mode": sample_mode,
            "seed": seed,
            "steps": stats["steps"],
            "action_dim": len(stats["dim_mae"]),
            "action_mae_rad": stats["action_mae"],
            "action_rmse_rad": stats["action_rmse"],
            "action_mae_first_step_rad": float(stats["step_mae"][0]),
            "action_mae_rad_valid": stats["action_mae_valid"],
            "action_rmse_rad_valid": stats["action_rmse_valid"],
            "padded_steps": stats["padded_steps"],
            "checkpoint_sha256": checkpoint_sha,
            "dataset_info_sha256": dataset_info_sha,
        }
        row["legacy_action_mae_mixed_unit"] = stats["action_mae"]
        row["legacy_action_rmse_mixed_unit"] = stats["action_rmse"]
        if schema is not None:
            valid_mask = np.asarray(stats["valid_mask"], dtype=bool)
            for unit, values in stats["unit_metrics"].items():
                key = UNIT_METRIC_KEYS.get(unit, unit)
                unit_abs_sum[unit] = unit_abs_sum.get(unit, 0.0) + float(
                    np.abs(np.asarray(stats["signed_error"], dtype=np.float64))[:, values["dimensions"]].sum()
                )
                unit_abs_count[unit] = unit_abs_count.get(unit, 0) + int(
                    np.asarray(stats["signed_error"]).shape[0] * len(values["dimensions"])
                )
                unit_sq_sum[unit] = unit_sq_sum.get(unit, 0.0) + float(
                    np.asarray(stats["squared_error"], dtype=np.float64)[:, values["dimensions"]].sum()
                )
                unit_sq_count[unit] = unit_sq_count.get(unit, 0) + int(
                    np.asarray(stats["squared_error"]).shape[0] * len(values["dimensions"])
                )
                unit_abs_sum_valid[unit] = unit_abs_sum_valid.get(unit, 0.0) + float(
                    np.abs(np.asarray(stats["signed_error"], dtype=np.float64))[valid_mask][:, values["dimensions"]].sum()
                )
                unit_abs_count_valid[unit] = unit_abs_count_valid.get(unit, 0) + int(
                    valid_mask.sum() * len(values["dimensions"])
                )
                unit_sq_sum_valid[unit] = unit_sq_sum_valid.get(unit, 0.0) + float(
                    np.asarray(stats["squared_error"], dtype=np.float64)[valid_mask][:, values["dimensions"]].sum()
                )
                unit_sq_count_valid[unit] = unit_sq_count_valid.get(unit, 0) + int(
                    valid_mask.sum() * len(values["dimensions"])
                )
                row[f"{key}_mae_{unit}"] = values["mae"]
                row[f"{key}_rmse_{unit}"] = values["rmse"]
                row[f"{key}_mae_{unit}_valid"] = values["mae_valid"]
                row[f"{key}_rmse_{unit}_valid"] = values["rmse_valid"]
            if not per_dim_sq:
                per_dim_sq = [[] for _ in stats["dim_rmse"]]
                per_dim_sq_valid = [[] for _ in stats["dim_rmse"]]
            squared = np.asarray(stats["squared_error"], dtype=np.float64)
            for dim in range(squared.shape[1]):
                per_dim_sq[dim].append(float(squared[:, dim].mean()))
                per_dim_sq_valid[dim].append(float(squared[valid_mask][:, dim].mean()))
            row["action_names"] = stats["action_names"]
            row["action_units"] = stats["action_units"]
            row["prediction"] = prediction[: stats["steps"]].tolist()
            row["target"] = np.asarray(ground_truth, dtype=np.float32)[: stats["steps"]].tolist()
            row["signed_error"] = stats["signed_error"]
            row["abs_error"] = stats["abs_error"]
            row["squared_error"] = stats["squared_error"]
            row["valid_mask"] = stats["valid_mask"]
        samples_rows.append(row)
    if not samples_rows:
        raise DatasetError("evaluation produced no samples")
    metrics = {
        "action_mae": abs_sum / abs_count,
        "action_rmse": float(np.mean(rmse_frames)),
        "action_mae_first_step": float(np.mean(first_step_values)),
        "action_mae_valid": abs_sum_valid / abs_count_valid,
        "action_rmse_valid": float(np.mean(rmse_valid_frames)),
        "per_dim_mae": [float(np.mean(values)) for values in per_dim],
        "per_dim_mae_valid": [float(np.mean(values)) for values in per_dim_valid],
        "n_samples": len(samples_rows),
        "chunk_size": chunk,
        "action_dim": len(per_dim),
        "steps": int(sum(row["steps"] for row in samples_rows)),
        "valid_steps": int(sum(row["steps"] - row["padded_steps"] for row in samples_rows)),
        "padded_steps": int(sum(row["padded_steps"] for row in samples_rows)),
        "mae_by_step": [
            float(np.mean(values)) if values else None for values in step_values
        ],
        "count_by_step": [len(values) for values in step_values],
    }
    if schema is not None:
        unit_consistent: dict[str, Any] = {
            "contract": EVAL_CONTRACT,
            "action_names": list(schema[0]),
            "action_units": list(schema[1]),
            "per_unit": {},
            "per_dim_mae": metrics["per_dim_mae"],
            "per_dim_mae_valid": metrics["per_dim_mae_valid"],
            "per_dim_rmse": [
                float(np.sqrt(np.mean(values))) if values else None
                for values in per_dim_sq
            ],
            "per_dim_rmse_valid": [
                float(np.sqrt(np.mean(values))) if values else None
                for values in per_dim_sq_valid
            ],
        }
        for unit in sorted(unit_abs_sum):
            unit_consistent["per_unit"][unit] = {
                "mae": unit_abs_sum[unit] / unit_abs_count[unit],
                "rmse": float(np.sqrt(unit_sq_sum[unit] / unit_sq_count[unit])),
                "mae_valid": unit_abs_sum_valid[unit] / unit_abs_count_valid[unit],
                "rmse_valid": float(
                    np.sqrt(unit_sq_sum_valid[unit] / unit_sq_count_valid[unit])
                ),
            }
            key = UNIT_METRIC_KEYS.get(unit, unit)
            for suffix in ("mae", "rmse", "mae_valid", "rmse_valid"):
                metrics[f"{key}_{suffix}_{unit}"] = unit_consistent["per_unit"][unit][suffix]
        metrics["unit_consistent"] = unit_consistent
    metrics["legacy_mixed_unit"] = {
        "action_mae": metrics["action_mae"],
        "action_rmse": metrics["action_rmse"],
        "note": (
            "legacy aggregate: mean over dimensions with mixed physical units; "
            "not a pure-rad or unit-consistent metric"
        ),
    }
    source_class = _source_class(Path(val_root))
    payload: dict[str, Any] = {
        "schema": "jcheng.m2.eval.v1",
        "date": datetime.now(timezone.utc).isoformat(),
        "tool": _tool_block(),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": checkpoint_sha,
        "seed": seed,
        "val_dataset": {
            "root": str(val_root),
            "info_sha256": file_sha256(Path(val_root) / "meta" / "info.json"),
            "features": sorted(info["features"]),
            "fps": fps,
            "source_class": source_class,
            "split": split,
            "sample_mode": sample_mode,
        },
        "metrics": metrics,
        "evaluation_contract": EVAL_CONTRACT if schema is not None else "legacy-v1",
        "action_schema": (
            None
            if schema is None
            else {"names": list(schema[0]), "units": list(schema[1])}
        ),
        "limitations": _limitations(source_class, split=split),
    }
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if jsonl_out is not None:
        jsonl_out = Path(jsonl_out)
        jsonl_out.parent.mkdir(parents=True, exist_ok=True)
        with jsonl_out.open("w", encoding="utf-8", newline="\n") as handle:
            for row in samples_rows:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
        payload["samples_jsonl"] = str(jsonl_out)
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="jcheng-eval",
        description=(
            "Offline M2 action-error harnesses. The teacher-forced command is the "
            "EVAL.md v1 metric; rollout is a diagnostic, not acceptance."
        ),
    )
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command")

    teacher = sub.add_parser(
        "teacher", help="teacher-forced action error (EVAL.md v1 metric)"
    )
    teacher.add_argument("--checkpoint", required=True)
    teacher.add_argument("--dataset", required=True)
    teacher.add_argument("--out", required=True)
    teacher.add_argument("--samples", type=int, default=10)
    teacher.add_argument("--seed", type=int, default=0)
    teacher.add_argument("--split", choices=list(SPLITS), default="held_out")
    teacher.add_argument(
        "--sample-mode", choices=list(SAMPLE_MODES), default="sequential"
    )
    teacher.add_argument("--jsonl", default=None, help="write per-sample JSONL")
    teacher.add_argument(
        "--action-names",
        default=None,
        help="comma-separated action dimension names (must match the dataset)",
    )
    teacher.add_argument(
        "--action-units",
        default=None,
        help="comma-separated units per action dimension, e.g. rad,rad,rad,rad,rad,rad,m",
    )

    roll = sub.add_parser(
        "rollout", help="shadow rollout diagnostics (not acceptance)"
    )
    roll.add_argument("--checkpoint", required=True)
    roll.add_argument("--dataset", required=True)
    roll.add_argument("--out", required=True)
    roll.add_argument(
        "--modes", choices=["feedback", "chunked", "both"], default="both"
    )
    roll.add_argument("--split", choices=list(SPLITS), default="held_out")
    roll.add_argument("--seed", type=int, default=0)
    roll.add_argument("--max-steps", type=int, default=None)
    roll.add_argument("--jsonl", default=None, help="write per-step JSONL")
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments, keeping the flat pre-subcommand form working."""
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] not in ("teacher", "rollout", "-h", "--help", "--version"):
        args = ["teacher", *args]
    return build_parser().parse_args(args)


def _cmd_eval(args: argparse.Namespace) -> int:
    payload = evaluate_checkpoint(
        checkpoint=Path(args.checkpoint),
        val_root=Path(args.dataset),
        out=Path(args.out),
        samples=args.samples,
        seed=args.seed,
        split=args.split,
        sample_mode=args.sample_mode,
        jsonl_out=Path(args.jsonl) if args.jsonl else None,
        action_units=(
            parse_action_units(args.action_units) if args.action_units else None
        ),
        action_names=(
            _parse_action_names(args.action_names) if args.action_names else None
        ),
    )
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        build_parser().print_help()
        return 2
    parsed = parse_args(args)
    try:
        if parsed.command == "rollout":
            from .rollout import rollout_command

            return rollout_command(parsed)
        if parsed.command is None:
            build_parser().print_help()
            return 2
        return _cmd_eval(parsed)
    except (DatasetError, DependencyError, UsageError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return exc.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
