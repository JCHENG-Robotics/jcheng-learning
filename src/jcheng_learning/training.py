"""Shared execution of the official ``lerobot-train`` CLI.

Both the M2 rehearsal harness and the formal M2 entry use this module, so they
record the same command shape, camera rename map and checkpoint hashing. It
does not import torch, start a robot or write outside the requested paths.
"""

from __future__ import annotations

import importlib.metadata
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .errors import DatasetError
from .io.hashing import file_sha256
from .lerobot import LeRobotV3Reader
from .provenance import repo_root


def package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except Exception:
        return "unknown"


def checkpoint_dir(out: Path, steps: int) -> Path:
    candidate = out / "checkpoints" / f"{steps:06d}" / "pretrained_model"
    if candidate.is_dir():
        return candidate
    candidates = sorted(out.glob("checkpoints/*/pretrained_model"))
    if not candidates:
        raise DatasetError(f"no checkpoint under {out / 'checkpoints'}")
    return candidates[-1]


def checkpoint_hashes(checkpoint: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for path in sorted(checkpoint.rglob("*")):
        if path.is_file():
            hashes[path.relative_to(checkpoint).as_posix()] = file_sha256(path)
    return hashes


def camera_plan(train_root: Path) -> tuple[list[str], dict[str, str], int]:
    """Return ``(camera keys, rename map, empty cameras)`` for a dataset root."""

    reader = LeRobotV3Reader(train_root)
    cameras = [key.split(".")[-1] for key in reader.image_keys]
    if not cameras:
        raise DatasetError("training dataset has no cameras")
    rename_map = {
        f"observation.images.{key}": f"observation.images.camera{index + 1}"
        for index, key in enumerate(cameras)
    }
    return cameras, rename_map, max(0, 3 - len(cameras))


def run_lerobot_train(
    *,
    train_root: Path,
    out: Path,
    steps: int,
    batch_size: int,
    grad_accum: int,
    seed: int,
    policy_path: str,
    job_name: str,
    dataset_repo_id: str,
    policy_repo_id: str,
    save_freq: int | None = None,
    num_workers: int = 0,
    timeout_s: int = 900,
) -> dict[str, Any]:
    """Run ``lerobot-train`` once and return its command, timing and log path.

    The caller owns the train record and decides what a non-zero exit means.
    """

    if steps < 1 or batch_size < 1 or grad_accum < 1:
        raise DatasetError("steps, batch_size and grad_accum must be positive")
    cameras, rename_map, empty_cameras = camera_plan(Path(train_root))
    out = Path(out)
    if out.exists():
        raise DatasetError(f"output already exists: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    executable = Path(sys.executable).with_name("lerobot-train")
    lerobot_train = str(executable) if executable.is_file() else "lerobot-train"
    command = [
        lerobot_train,
        f"--policy.path={policy_path}",
        f"--policy.repo_id={policy_repo_id}",
        "--policy.push_to_hub=false",
        f"--policy.empty_cameras={empty_cameras}",
        "--policy.device=cuda",
        f"--dataset.repo_id={dataset_repo_id}",
        f"--dataset.root={train_root}",
        f"--rename_map={json.dumps(rename_map, separators=(',', ':'))}",
        f"--batch_size={batch_size}",
        f"--accelerator.gradient_accumulation.steps={grad_accum}",
        f"--steps={steps}",
        f"--num_workers={num_workers}",
        f"--save_freq={save_freq if save_freq is not None else steps}",
        "--log_freq=1",
        f"--output_dir={out}",
        f"--job_name={job_name}",
        "--trackio.enable=false",
        f"--seed={seed}",
    ]
    started = datetime.now(timezone.utc).isoformat()
    started_monotonic = time.monotonic()
    result = subprocess.run(
        command,
        cwd=str(repo_root()),
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    duration = round(time.monotonic() - started_monotonic, 3)
    out.mkdir(exist_ok=True)
    log = out / "train.log"
    log.write_text(result.stdout + result.stderr, encoding="utf-8")
    return {
        "command": command,
        "started_at": started,
        "duration_s": duration,
        "returncode": result.returncode,
        "error": (result.stderr or result.stdout)[-2000:],
        "log": str(log),
        "cameras": cameras,
        "rename_map": rename_map,
        "empty_cameras": empty_cameras,
    }
