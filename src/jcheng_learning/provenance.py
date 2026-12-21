"""Provenance helpers shared by generators and importers."""

from __future__ import annotations

import hashlib
import math
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .errors import DatasetError
from .io.jsonl import read_jsonl
from .version import CONTRACT_HASH, __version__


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def git_info() -> tuple[str, bool]:
    root = repo_root()
    try:
        head = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "-C", str(root), "status", "--porcelain"],
                capture_output=True,
                text=True,
                timeout=5,
                check=True,
            ).stdout.strip()
        )
        return head, dirty
    except (OSError, subprocess.SubprocessError):
        return "unknown", True


def lock_sha256() -> str | None:
    lock = repo_root() / "uv.lock"
    if not lock.is_file():
        return None
    return "sha256:" + hashlib.sha256(lock.read_bytes()).hexdigest()


def software_block() -> dict[str, Any]:
    commit, dirty = git_info()
    return {
        "jcheng_learning": __version__,
        "git_commit": commit,
        "git_dirty": dirty,
        "contract_hash": CONTRACT_HASH,
        "python": platform.python_version(),
        "lock_sha256": lock_sha256(),
    }


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def has_imported_piper_state(provenance: dict[str, Any]) -> bool:
    """Older PiPER importers labelled a copy of observation.state as a bus read."""
    steps = provenance.get("transformations")
    return isinstance(steps, list) and any(
        isinstance(step, dict) and step.get("operation") == "import-own-real-lerobot-v3"
        for step in steps
    )


_STATE_DERIVED_IMPORT_OPERATIONS = {
    "import-own-real-lerobot-v3",
    "import-legacy-dualarm-lerobot-v3",
}
_STATE_DERIVED_SOURCES = {
    "lerobot.observation.state",
    "observation.state",
    "command_cache",
}


def has_state_derived_import(provenance: dict[str, Any]) -> bool:
    """True when the dataset was derived from LeRobot state columns.

    The operation alone is not proof of a copied bus read; it means the import
    path observed ``observation.state`` rather than an independent bus read.
    """
    steps = provenance.get("transformations")
    if not isinstance(steps, list):
        return False
    for step in steps:
        if not isinstance(step, dict):
            continue
        if step.get("operation") in _STATE_DERIVED_IMPORT_OPERATIONS:
            return True
        params = step.get("params")
        if isinstance(params, dict) and params.get("mapping") == "source_frames.jsonl":
            return True
    return False


def independent_measurement_problem(
    episode_dir: Path,
    frames: list[dict[str, Any]],
    dimension: int,
) -> str | None:
    """Return why an episode lacks independent measurement evidence, or None.

    ``truth_source=bus_read`` is only supported by per-episode records that
    name a non-state source, are not marked state-derived and carry finite
    joint positions inside the episode time span. A copied state vector or a
    derived record therefore cannot qualify as an independent measurement.
    """
    path = Path(episode_dir) / "measurements.jsonl"
    if not path.is_file():
        return "missing measurements.jsonl"
    try:
        rows = [row for _, row in read_jsonl(path)]
    except DatasetError as exc:
        return str(exc)
    if not rows:
        return "measurements.jsonl is empty"
    if not frames:
        return "episode has no frames"
    first_t = frames[0].get("t_ns")
    last_t = frames[-1].get("t_ns")
    if type(first_t) is not int or type(last_t) is not int:
        return "episode frames lack timestamps"
    in_span = False
    for index, row in enumerate(rows, 1):
        source = row.get("source")
        independent = row.get("independent", True)
        if independent is not True or (
            isinstance(source, str) and source.strip().lower() in _STATE_DERIVED_SOURCES
        ):
            return f"measurement {index} is state-derived, not independent"
        if not isinstance(source, str) or not source.strip():
            return f"measurement {index} has no source"
        stamp = row.get("t_ns")
        if type(stamp) is not int or stamp < 0:
            return f"measurement {index} has an invalid t_ns"
        positions = row.get("positions_rad")
        if not isinstance(positions, list) or len(positions) != dimension:
            return f"measurement {index} lacks {dimension}-dim positions_rad"
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            for value in positions
        ):
            return f"measurement {index} has non-finite positions_rad"
        if first_t <= stamp <= last_t:
            in_span = True
    if not in_span:
        return "no independent measurement covers the episode time span"
    return None
