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
    return {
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
        ground_truth = sample.pop("action")
        pad = sample.pop("action_is_pad", None)
        batch = preprocess(sample)
        with torch.inference_mode():
            prediction = postprocess(policy.predict_action_chunk(batch))
        if prediction.ndim == 3:
            prediction = prediction[0]
        prediction = prediction.detach().float().cpu().numpy()
        stats = frame_error_stats(prediction, ground_truth, pad)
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
        samples_rows.append(
            {
                "schema": "jcheng.m2.eval.sample.v1",
                "sample_id": f"seed{seed}-sample{position:04d}",
                "sample_index": int(index),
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
        )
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
