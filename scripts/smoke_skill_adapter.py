#!/usr/bin/env python3
"""Smoke-test the runtime SmolVLA adapter on one recorded observation.

This is an offline adapter check, not an evaluation. It loads the formal
checkpoint with the node's pre/post processor path, feeds one recorded frame
(state + both camera views) and compares the predicted chunk with the recorded
chunk. It needs the training extra (torch/lerobot), CUDA and the recorded val
export; it never opens a robot, joins DDS or publishes anything.

The runtime node uses the same adapter class; a gross preprocessing mismatch
(wrong channel order, range or camera mapping) shows up as a large error here.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "ros2_ws" / "src" / "jcheng_learning_inference"))

from jcheng_learning.inference.models import Observation  # noqa: E402
from jcheng_learning.io.hashing import file_sha256  # noqa: E402
from jcheng_learning_inference.adapter import SmolVLAAdapter  # noqa: E402

DEFAULT_CHECKPOINT = (
    "/opt/jcheng/models/m2-formal-piper-x-v1-20261130/checkpoints/008000/pretrained_model"
)
DEFAULT_DATASET = "/home/jerichocheng/datasets/jcheng-work/m2-formal-20261130/lerobot-val"
DEFAULT_TASK = "商品整理"


def _version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "unknown"


def _to_pil(value) -> Image.Image:
    array = value.detach().cpu().numpy()
    if array.ndim == 3 and array.shape[0] in (1, 3):
        array = np.transpose(array, (1, 2, 0))
    if array.dtype != np.uint8:
        array = np.clip(array * 255.0, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(array)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--task", default=DEFAULT_TASK)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    checkpoint = Path(args.checkpoint)
    dataset_root = Path(args.dataset)
    info = json.loads((dataset_root / "meta" / "info.json").read_text(encoding="utf-8"))
    fps = int(info["fps"])
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    adapter = SmolVLAAdapter(checkpoint, device=args.device, task=args.task)
    chunk = adapter.chunk_size
    dataset = LeRobotDataset(
        "local/m2-adapter-smoke",
        root=dataset_root,
        delta_timestamps={"action": [i / fps for i in range(chunk)]},
    )
    if not 0 <= args.frame < len(dataset):
        raise SystemExit(f"frame {args.frame} is outside 0..{len(dataset) - 1}")
    sample = dict(dataset[args.frame])
    truth = np.asarray(sample.pop("action"), dtype=np.float32)
    state = np.asarray(sample["observation.state"], dtype=np.float32)
    images = {
        "top": _to_pil(sample["observation.images.top"]),
        "left_wrist": _to_pil(sample["observation.images.left_wrist"]),
    }
    observation = Observation(
        timestamp_ns=1, state=state.tolist(), truth="measured", images=images
    )
    prediction = np.asarray(adapter.predict_chunk(observation), dtype=np.float32)
    error = prediction - truth[: prediction.shape[0]]
    result = {
        "schema": "jcheng.m3.adapter-smoke.v1",
        "date": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": (
            "sha256:" + file_sha256(checkpoint / "model.safetensors")
            if (checkpoint / "model.safetensors").is_file()
            else None
        ),
        "dataset": str(dataset_root),
        "dataset_info_sha256": "sha256:"
        + file_sha256(dataset_root / "meta" / "info.json"),
        "frame": args.frame,
        "task": args.task,
        "seed": args.seed,
        "device": args.device,
        "tool": {
            "torch": _version("torch"),
            "lerobot": _version("lerobot"),
            "numpy": _version("numpy"),
            "python": sys.version.split()[0],
        },
        "chunk_size": chunk,
        "prediction_shape": list(prediction.shape),
        "finite": bool(np.isfinite(prediction).all()),
        "action_mae_rad": float(np.abs(error).mean()),
        "action_rmse_rad": float(np.sqrt((error**2).mean())),
        "first_step_mae_rad": float(np.abs(prediction[0] - truth[0]).mean()),
        "first_step_prediction": prediction[0].tolist(),
        "first_step_truth": truth[0].tolist(),
        "state": state.tolist(),
        "cuda_memory_mib": (
            float(torch.cuda.max_memory_allocated() / 2**20)
            if torch.cuda.is_available()
            else 0.0
        ),
        "limitations": [
            "One recorded held-out frame; this is not an evaluation or acceptance.",
            "The full teacher-forced record is evidence/20261130_m2-formal-train.",
            "No robot, DDS, lease or motion path is used.",
        ],
    }
    text = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
