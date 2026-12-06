"""Dataset inventory for the OCU historical-experience workstream.

The inventory is deliberately conservative: it reads the dataset manifest and
``SHA256SUMS``, never the images, and it never copies raw data into a
repository. ``root_sha256`` is the SHA-256 of the checksum manifest, matching
the native dataset contract.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import yaml

SCHEMA = "jcheng.experience.dataset_inventory.v1"


class InventoryError(ValueError):
    """The dataset root is not a native ``jcheng.dataset.v1`` store."""


@dataclass(frozen=True)
class DatasetRecord:
    dataset_id: str
    root: str
    schema: str
    source_class: str
    robot: str
    profile_version: str
    dof: int
    frames: int
    episodes: int
    duration_s: float
    size_bytes: int
    root_sha256: str
    truth: str
    truth_source: str
    tasks: tuple[str, ...]
    cameras: tuple[str, ...]
    outcomes: dict[str, int]
    quality: dict[str, Any] | None

    def as_dict(self) -> dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "root": self.root,
            "schema": self.schema,
            "source_class": self.source_class,
            "robot": self.robot,
            "profile_version": self.profile_version,
            "dof": self.dof,
            "frames": self.frames,
            "episodes": self.episodes,
            "duration_s": self.duration_s,
            "size_bytes": self.size_bytes,
            "root_sha256": self.root_sha256,
            "truth": self.truth,
            "truth_source": self.truth_source,
            "tasks": list(self.tasks),
            "cameras": list(self.cameras),
            "outcomes": self.outcomes,
            "quality": self.quality,
        }


def root_fingerprint(root: str | Path) -> str:
    sums = Path(root) / "SHA256SUMS"
    if not sums.is_file():
        raise InventoryError(f"{root}: no SHA256SUMS")
    return "sha256:" + hashlib.sha256(sums.read_bytes()).hexdigest()


def _duration(manifest: dict[str, Any]) -> float:
    total = 0.0
    for episode in manifest.get("episodes", []):
        try:
            total += float(episode.get("duration_s", 0.0))
        except (TypeError, ValueError):
            continue
    return total


def inventory_dataset(root: str | Path, *, quality_path: str | Path | None = None) -> DatasetRecord:
    """Read one native dataset root without verifying every file hash."""

    base = Path(root)
    manifest_path = base / "dataset.yaml"
    if not manifest_path.is_file():
        raise InventoryError(f"{base}: no dataset.yaml")
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise InventoryError(f"{base}: dataset.yaml is not a mapping")
    if manifest.get("schema") != "jcheng.dataset.v1":
        raise InventoryError(f"{base}: unsupported schema {manifest.get('schema')!r}")
    episodes = manifest.get("episodes") or []
    if not isinstance(episodes, list):
        raise InventoryError(f"{base}: episodes must be a list")
    robot = manifest.get("robot") or {}
    state = manifest.get("state") or {}
    outcomes: dict[str, int] = {}
    for episode in episodes:
        outcome = str(episode.get("outcome", "unknown"))
        outcomes[outcome] = outcomes.get(outcome, 0) + 1
    cameras = tuple(sorted((manifest.get("cameras") or {}).keys())) if isinstance(manifest.get("cameras"), dict) else tuple()
    quality = None
    if quality_path is not None:
        quality = json.loads(Path(quality_path).read_text(encoding="utf-8"))
    return DatasetRecord(
        dataset_id=str(manifest.get("dataset_id", base.name)),
        root=str(base),
        schema=str(manifest.get("schema")),
        source_class=str(manifest.get("source_class", "unknown")),
        robot=str(robot.get("adapter_id", "unknown")),
        profile_version=str(robot.get("adapter_version", "unknown")),
        dof=int(robot.get("dof", 0)),
        frames=sum(int(episode.get("frames", 0)) for episode in episodes),
        episodes=len(episodes),
        duration_s=_duration(manifest),
        size_bytes=sum(path.stat().st_size for path in base.rglob("*") if path.is_file()),
        root_sha256=root_fingerprint(base),
        truth=str(state.get("truth", "unknown")),
        truth_source=str(state.get("truth_source", "unknown")),
        tasks=tuple(sorted({str(episode.get("task", "")) for episode in episodes if episode.get("task")})),
        cameras=cameras,
        outcomes=outcomes,
        quality=quality,
    )


def inventory_tree(root: str | Path, *, quality_dir: str | Path | None = None) -> dict[str, Any]:
    """Inventory every native dataset directly below ``root``."""

    base = Path(root)
    records = []
    for candidate in sorted(base.iterdir()):
        if not candidate.is_dir() or not (candidate / "dataset.yaml").is_file():
            continue
        quality = None
        if quality_dir is not None:
            expected = Path(quality_dir) / f"{candidate.name}.quality.json"
            quality = expected if expected.is_file() else None
        records.append(inventory_dataset(candidate, quality_path=quality).as_dict())
    return {
        "schema": SCHEMA,
        "root": str(base),
        "datasets": records,
        "totals": {
            "datasets": len(records),
            "episodes": sum(item["episodes"] for item in records),
            "frames": sum(item["frames"] for item in records),
            "size_bytes": sum(item["size_bytes"] for item in records),
        },
    }


def write_inventory(inventory: dict[str, Any], path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(inventory, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return target


def inventory_paths(paths: Iterable[str]) -> list[DatasetRecord]:
    return [inventory_dataset(path) for path in paths]
