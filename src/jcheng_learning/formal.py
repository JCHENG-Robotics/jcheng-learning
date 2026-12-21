"""Formal M2 entry: a pre-registered config over a native dataset.

This is the non-rehearsal path. It refuses to start unless the config pins the
dataset identity and root hash, the train/validation episode lists are disjoint
and every episode exists, and own-real state is measured by a bus read. The
native dataset is exported into two LeRobot v3 roots with episode selection,
then ``lerobot-train`` runs with the configured budget. The record captures the
config hash, the frozen split and both exports. ``--reuse-exports`` resumes
after a failed training step: it adopts existing exports only when their
sidecars and LeRobot metadata match the pinned dataset, split, mode and repo
id, and marks the record with ``exports.reused``.

No robot, camera, DDS or motion path is touched.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import jsonschema
import yaml

from .errors import DatasetError, UsageError
from .io.hashing import file_sha256
from .lerobot.export import ExportResult, export_native_dataset
from .native import NativeDatasetReader
from .provenance import (
    git_info,
    has_state_derived_import,
    independent_measurement_problem,
    lock_sha256,
)
from .training import (
    checkpoint_dir,
    checkpoint_hashes,
    package_version,
    run_lerobot_train,
)
from .version import __version__

CONFIG_SCHEMA = "jcheng.m2.train-config.v1"
_TRAIN_RECORD_SCHEMA = "jcheng.m2.train-record.v1"
_SCHEMA_PATH = (
    Path(__file__).resolve().parent / "schemas" / f"{CONFIG_SCHEMA}.schema.json"
)


def load_formal_config(path: Path) -> dict[str, Any]:
    """Load and strictly validate a formal M2 training config."""

    path = Path(path)
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise UsageError(f"{path}: invalid YAML: {exc}") from exc
    except OSError as exc:
        raise UsageError(f"{path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise UsageError(f"{path}: config must be a YAML object")
    try:
        schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:  # pragma: no cover - packaged file
        raise DatasetError(f"cannot load {_SCHEMA_PATH}: {exc}") from exc
    try:
        jsonschema.validate(payload, schema)
    except jsonschema.ValidationError as exc:
        where = "/".join(str(part) for part in exc.absolute_path) or "<root>"
        raise UsageError(f"{path}: schema violation at {where}: {exc.message}") from exc
    if payload.get("schema") != CONFIG_SCHEMA:
        raise UsageError(f"{path}: expected schema {CONFIG_SCHEMA}")
    return payload


def _episode_frames(manifest: dict[str, Any]) -> dict[str, int]:
    entries = manifest.get("episodes")
    if not isinstance(entries, list) or not entries:
        raise DatasetError("dataset manifest has no episodes")
    try:
        return {
            str(entry["id"]): int(entry["frames"])
            for entry in entries
        }
    except (KeyError, TypeError, ValueError) as exc:
        raise DatasetError(f"dataset manifest episode entry is invalid: {exc}") from exc


def _check_split(
    config: dict[str, Any], manifest: dict[str, Any]
) -> tuple[list[str], list[str]]:
    known = _episode_frames(manifest)
    train = [str(item) for item in config["split"]["train_episodes"]]
    validation = [str(item) for item in config["split"]["validation_episodes"]]
    overlap = sorted(set(train) & set(validation))
    if overlap:
        raise DatasetError(f"train and validation episodes overlap: {', '.join(overlap)}")
    missing = [item for item in train + validation if item not in known]
    if missing:
        raise DatasetError(f"split names unknown episodes: {', '.join(missing)}")
    return train, validation


def _check_dataset(
    config: dict[str, Any], dataset_root: Path, *, verify: bool
) -> NativeDatasetReader:
    reader = NativeDatasetReader(Path(dataset_root), verify=verify)
    manifest = reader.manifest
    expected = config["dataset"]

    if reader.dataset_id != expected["dataset_id"]:
        raise DatasetError(
            f"dataset id {reader.dataset_id!r} != config {expected['dataset_id']!r}"
        )
    if manifest.get("source_class") != expected["source_class"]:
        raise DatasetError(
            f"source class {manifest.get('source_class')!r} != "
            f"config {expected['source_class']!r}"
        )
    profile = str(manifest.get("robot", {}).get("adapter_id"))
    if profile != expected["profile"]:
        raise DatasetError(
            f"robot profile {profile!r} != config {expected['profile']!r}"
        )
    state = manifest.get("state", {})
    if state.get("truth") != "measured":
        raise DatasetError(
            f"formal M2 requires state.truth=measured, got {state.get('truth')!r}"
        )
    if expected["source_class"] == "own-real" and state.get("truth_source") != "bus_read":
        raise DatasetError(
            "formal M2 own-real training requires state.truth_source=bus_read"
        )
    if expected["source_class"] == "own-real":
        if has_state_derived_import(reader.provenance):
            raise DatasetError(
                "imported LeRobot state lacks independent bus measurement evidence"
            )
        dimension = len(state.get("names", []))
        for episode in reader.episodes():
            problem = independent_measurement_problem(
                episode.directory, list(episode.frames), dimension
            )
            if problem:
                raise DatasetError(
                    "formal M2 own-real training requires independent measurement "
                    f"evidence: {episode.episode_id}: {problem}"
                )
    actual_root = "sha256:" + reader.root_hash
    if actual_root != expected["root_sha256"]:
        raise DatasetError(
            f"dataset root hash {actual_root} != config {expected['root_sha256']}"
        )
    return reader


def formal_plan(
    *,
    config_path: Path,
    dataset_root: Path,
    work_dir: Path | None = None,
    verify: bool = True,
) -> dict[str, Any]:
    """Validate the config and dataset, and describe the run without training."""

    config = load_formal_config(config_path)
    reader = _check_dataset(config, dataset_root, verify=verify)
    train, validation = _check_split(config, reader.manifest)
    frames = _episode_frames(reader.manifest)
    training = config["training"]
    grad_accum = int(training["grad_accum"])
    updates = int(training["optimizer_updates"])
    return {
        "schema": "jcheng.m2.train-plan.v1",
        "dry_run": True,
        "config": {
            "path": str(config_path),
            "sha256": "sha256:" + file_sha256(Path(config_path)),
        },
        "dataset": {
            "dataset_id": reader.dataset_id,
            "root": str(dataset_root),
            "root_sha256": "sha256:" + reader.root_hash,
            "source_class": reader.manifest.get("source_class"),
            "profile": reader.manifest.get("robot", {}).get("adapter_id"),
            "episodes": len(frames),
            "frames": sum(frames.values()),
            "verified": verify,
        },
        "split": {
            "train_episodes": train,
            "validation_episodes": validation,
            "train_frames": sum(frames[item] for item in train),
            "validation_frames": sum(frames[item] for item in validation),
        },
        "training": {
            "policy": training["policy"],
            "batch_size": int(training["batch_size"]),
            "grad_accum": grad_accum,
            "optimizer_updates": updates,
            "micro_steps": updates * grad_accum,
            "effective_batch_size": int(training["batch_size"]) * grad_accum,
            "seed": int(training["seed"]),
            "job_name": training["job_name"],
        },
        "exports": (
            {
                "train": str(Path(work_dir) / "lerobot-train"),
                "validation": str(Path(work_dir) / "lerobot-val"),
            }
            if work_dir is not None
            else None
        ),
    }


def _tool_block() -> dict[str, Any]:
    commit, dirty = git_info()
    return {
        "jcheng_learning": __version__,
        "lerobot": package_version("lerobot"),
        "torch": package_version("torch"),
        "git_commit": commit,
        "git_dirty": dirty,
        "lock_sha256": lock_sha256(),
        "python": sys.version.split()[0],
    }


def _export_block(result: ExportResult) -> dict[str, Any]:
    return {
        "root": str(result.root),
        "episodes": result.episodes,
        "frames": result.frames,
        "dropped_frames": result.dropped_frames,
        "info_sha256": file_sha256(result.root / "meta" / "info.json"),
    }


def _load_export(
    root: Path,
    *,
    expected_episodes: list[str],
    expected_frames: int,
    expected_dataset_id: str,
    expected_root_sha256: str,
    expected_repo_id: str,
    expected_mode: str,
) -> ExportResult:
    """Validate an existing LeRobot export for a resumed formal run.

    The two exports cost about an hour for the 51-episode PiPER dataset, so a
    failed training step must be rerunnable without re-exporting. Reuse is
    accepted only when the export sidecar and the LeRobot metadata prove the
    tree came from the pinned dataset, split, mode and repo id.
    """

    root = Path(root)
    export_path = root / "jcheng" / "export.json"
    info_path = root / "meta" / "info.json"
    for path in (export_path, info_path):
        if not path.is_file():
            raise DatasetError(f"cannot reuse export {root}: missing {path.name}")
    try:
        export = json.loads(export_path.read_text(encoding="utf-8"))
        info = json.loads(info_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetError(f"cannot reuse export {root}: {exc}") from exc
    source = export.get("source", {})
    checks = {
        "source dataset": (source.get("dataset_id"), expected_dataset_id),
        "source root hash": (source.get("root_sha256"), expected_root_sha256),
        "repo id": (export.get("repo_id"), expected_repo_id),
        "mode": (export.get("mode"), expected_mode),
        "episode list": (list(export.get("episodes", [])), expected_episodes),
        "episode count": (int(info.get("total_episodes", -1)), len(expected_episodes)),
        "frame count": (int(info.get("total_frames", -1)), expected_frames),
    }
    for label, (actual, expected) in checks.items():
        if actual != expected:
            raise DatasetError(
                f"cannot reuse export {root}: {label} {actual!r} != {expected!r}"
            )
    return ExportResult(
        root=root,
        dataset_id=expected_dataset_id,
        episodes=len(expected_episodes),
        frames=expected_frames,
        dropped_frames=int(export.get("dropped_frames", 0)),
        lerobot_version=str(export.get("lerobot_version", "unknown")),
        episode_ids=tuple(expected_episodes),
    )


def train_formal(
    *,
    config_path: Path,
    dataset_root: Path,
    work_dir: Path,
    out: Path,
    verify: bool = True,
    timeout_s: int = 43200,
    reuse_exports: bool = False,
) -> dict[str, Any]:
    """Export the frozen split and run formal M2 training."""

    plan = formal_plan(
        config_path=config_path,
        dataset_root=dataset_root,
        work_dir=work_dir,
        verify=verify,
    )
    config = load_formal_config(config_path)
    work_dir = Path(work_dir)
    out = Path(out)
    mode = config["dataset"].get("export_mode", "images")
    job_name = str(config["training"]["job_name"])

    if reuse_exports:
        train_export = _load_export(
            work_dir / "lerobot-train",
            expected_episodes=plan["split"]["train_episodes"],
            expected_frames=plan["split"]["train_frames"],
            expected_dataset_id=plan["dataset"]["dataset_id"],
            expected_root_sha256=plan["dataset"]["root_sha256"],
            expected_repo_id=f"local/{job_name}-train",
            expected_mode=mode,
        )
        validation_export = _load_export(
            work_dir / "lerobot-val",
            expected_episodes=plan["split"]["validation_episodes"],
            expected_frames=plan["split"]["validation_frames"],
            expected_dataset_id=plan["dataset"]["dataset_id"],
            expected_root_sha256=plan["dataset"]["root_sha256"],
            expected_repo_id=f"local/{job_name}-val",
            expected_mode=mode,
        )
    else:
        if work_dir.exists() and any(work_dir.iterdir()):
            raise DatasetError(f"work directory is not empty: {work_dir}")
        # ``formal_plan`` already verified the tree when requested; do not
        # re-hash it twice more inside the two exports.
        train_export = export_native_dataset(
            Path(dataset_root),
            work_dir / "lerobot-train",
            mode=mode,
            episodes=plan["split"]["train_episodes"],
            repo_id=f"local/{job_name}-train",
            verify=False,
            validate_source=False,
        )
        validation_export = export_native_dataset(
            Path(dataset_root),
            work_dir / "lerobot-val",
            mode=mode,
            episodes=plan["split"]["validation_episodes"],
            repo_id=f"local/{job_name}-val",
            verify=False,
            validate_source=False,
        )

    training = config["training"]
    run = run_lerobot_train(
        train_root=train_export.root,
        out=out,
        steps=plan["training"]["micro_steps"],
        batch_size=plan["training"]["batch_size"],
        grad_accum=plan["training"]["grad_accum"],
        seed=plan["training"]["seed"],
        policy_path=str(training["policy"]),
        job_name=job_name,
        dataset_repo_id=f"local/{job_name}-train",
        policy_repo_id=f"local/{job_name}",
        save_freq=(
            int(training["save_freq"]) if "save_freq" in training else None
        ),
        num_workers=int(training.get("num_workers", 0)),
        timeout_s=timeout_s,
    )
    record: dict[str, Any] = {
        "schema": _TRAIN_RECORD_SCHEMA,
        "mode": "formal",
        "tool": _tool_block(),
        "config": plan["config"],
        "dataset": plan["dataset"],
        "split": plan["split"],
        "exports": {
            "reused": reuse_exports,
            "train": _export_block(train_export),
            "validation": _export_block(validation_export),
        },
        "run": {
            "command": run["command"],
            "steps": plan["training"]["micro_steps"],
            "micro_steps": plan["training"]["micro_steps"],
            "optimizer_steps": plan["training"]["optimizer_updates"],
            "batch_size": plan["training"]["batch_size"],
            "grad_accum": plan["training"]["grad_accum"],
            "effective_batch_size": plan["training"]["effective_batch_size"],
            "seed": plan["training"]["seed"],
            "policy_path": plan["training"]["policy"],
            "job_name": job_name,
            "empty_cameras": run["empty_cameras"],
            "rename_map": run["rename_map"],
            "started_at": run["started_at"],
            "duration_s": run["duration_s"],
            "returncode": run["returncode"],
            "log": run["log"],
        },
    }
    if run["returncode"] != 0:
        record["result"] = "fail"
        record["error"] = run["error"]
        _write_record(out, record)
        raise DatasetError(
            f"formal M2 training failed with exit {run['returncode']}; "
            f"see {run['log']}"
        )
    checkpoint = checkpoint_dir(out, plan["training"]["micro_steps"])
    record["result"] = "pass"
    record["checkpoint"] = {
        "path": str(checkpoint),
        "files": checkpoint_hashes(checkpoint),
    }
    _write_record(out, record)
    return record


def _write_record(out: Path, record: dict[str, Any]) -> None:
    (Path(out) / "train-record.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
