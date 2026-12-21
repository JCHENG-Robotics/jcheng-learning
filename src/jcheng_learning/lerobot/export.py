"""Export a native dataset with the official LeRobot v3 writer.

The exporter never writes Parquet/MP4 itself. It calls
``LeRobotDataset.create/add_frame/save_episode/finalize`` from the pinned
``lerobot`` package (an optional dependency).
"""

from __future__ import annotations

import importlib.metadata
import json
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..errors import DatasetError, DependencyError
from ..io.hashing import file_sha256, root_hash
from ..io.jsonl import read_jsonl, write_jsonl
from ..io.paths import resolve_member
from ..native import Episode, NativeDatasetReader
from ..profiles import load_profile
from ..validate import validate_dataset
from .features import feature_map, feature_rename_map


@dataclass(frozen=True)
class ExportResult:
    root: Path
    dataset_id: str
    episodes: int
    frames: int
    dropped_frames: int
    lerobot_version: str
    episode_ids: tuple[str, ...] = ()


def _lerobot():
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError as exc:  # pragma: no cover - exercised by compat job
        raise DependencyError(
            "the lerobot extra (lerobot 0.7.1) is required for export"
        ) from exc
    return LeRobotDataset


def _lerobot_version() -> str:
    try:
        return importlib.metadata.version("lerobot")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _qc_root_sha256(source: Path) -> str:
    try:
        return "sha256:" + file_sha256(resolve_member(source, "SHA256SUMS"))
    except OSError as exc:
        raise DatasetError(f"could not read QC source SHA256SUMS: {source}") from exc


def export_native_dataset(
    source: Path,
    out: Path,
    *,
    mode: str = "images",
    include_images: bool = True,
    sample_policy: str = "strict",
    episodes: list[str] | None = None,
    repo_id: str | None = None,
    verify: bool = True,
    validate_source: bool = True,
    qc_selection: Path | None = None,
) -> ExportResult:
    if sample_policy != "strict":
        raise DatasetError("only --sample-policy strict is implemented")
    out = Path(out)
    report = None
    selection = None
    qc_root = None
    if qc_selection is not None:
        from ..qc import load_qc_selection, validate_qc_source

        if episodes is not None:
            raise DatasetError("QC selection cannot be combined with explicit episode IDs")
        if not verify or not validate_source:
            raise DatasetError("QC selection requires source integrity and quality validation")
        source = Path(source).resolve()
        if out.is_symlink():
            raise DatasetError(f"output already exists: {out}")
        out = out.resolve()
        if out.is_relative_to(source):
            raise DatasetError("QC export output must be outside the source dataset")
        if out.exists():
            raise DatasetError(f"output already exists: {out}")
        report = validate_qc_source(source)
        qc_root = report["dataset"]["root_sha256"]
        summary = report["summary"]
        if summary.get("usable_for_qc") is not True:
            raise DatasetError(f"automatic dataset validation did not pass ({summary['result']})")

    # In QC mode the full validator checks the source hashes as well as quality.
    reader = NativeDatasetReader(source, verify=verify and qc_selection is None)
    manifest = reader.manifest
    if qc_selection is None:
        selected = _select_episodes(list(reader.episodes()), episodes)
    else:
        selection = load_qc_selection(
            qc_selection,
            dataset_id=reader.dataset_id,
            root_sha256=qc_root,
            report=report,
        )
        selected = list(reader.episodes(episode_ids=selection.episode_ids))
        if _qc_root_sha256(source) != qc_root:
            raise DatasetError("QC source root hash changed during validation")
    profile = load_profile(str(manifest["robot"]["adapter_id"]))
    fps = int(manifest["timing"]["nominal_fps"])
    if out.exists():
        raise DatasetError(f"output already exists: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    cameras = list(manifest.get("cameras", [])) if include_images else []
    if include_images and not cameras:
        raise DatasetError("dataset has no declared cameras; use --no-images")
    features = feature_map(
        profile, cameras=cameras, include_images=include_images, mode=mode
    )
    LeRobotDataset = _lerobot()

    tmp_parent = Path(tempfile.mkdtemp(prefix=f".{out.name}.", dir=out.parent))
    tmp_root = tmp_parent / "lerobot"
    try:
        ds = LeRobotDataset.create(
            repo_id=repo_id or f"local/{reader.dataset_id}",
            fps=fps,
            features=features,
            root=tmp_root,
            robot_type=profile.id,
            use_videos=(mode == "videos"),
        )
        dropped = 0
        exported_frames = 0
        frame_map: list[dict[str, Any]] = []
        native_frames = sum(len(episode.frames) for episode in selected)
        for output_episode_index, episode in enumerate(selected):
            episode_frames = 0
            source_map = (
                f"episodes/{episode.episode_id}/source_frames.jsonl"
                if (episode.directory / "source_frames.jsonl").is_file() else None
            )
            source_rows: dict[int, dict[str, Any]] = {}
            if source_map is not None:
                for _, source_row in read_jsonl(episode.directory / "source_frames.jsonl"):
                    native_index = source_row.get("frame_index")
                    if (type(native_index) is not int or native_index < 0
                            or native_index in source_rows):
                        raise DatasetError(
                            f"{episode.episode_id}: invalid source frame mapping"
                        )
                    source_rows[native_index] = source_row
                if len(source_rows) != len(episode.frames):
                    raise DatasetError(
                        f"{episode.episode_id}: incomplete source frame mapping"
                    )
            for frame_index, frame in enumerate(episode.frames):
                if not frame.get("valid", True):
                    dropped += 1
                    continue
                row: dict[str, Any] = {
                    "observation.state": np.asarray(
                        frame["observation"]["state"], dtype=np.float32
                    ),
                    "action": np.asarray(frame["action"]["values"], dtype=np.float32),
                    "task": episode.meta["task"],
                }
                if include_images:
                    for camera in cameras:
                        key = str(camera["key"])
                        row[f"observation.images.{key}"] = episode.image(
                            frame_index, key
                        )
                ds.add_frame(row)
                source_row = source_rows.get(frame_index)
                frame_map.append({
                    "episode_id": episode.episode_id,
                    "native_frame_index": frame_index,
                    "output_episode_index": output_episode_index,
                    "output_frame_index": episode_frames,
                    "source_frame_index": (
                        source_row.get("source_frame_index")
                        if source_row is not None else frame.get("source_frame_index")
                    ),
                    "source_index": (
                        source_row.get("source_index")
                        if source_row is not None else frame.get("source_index")
                    ),
                    "source_map": source_map,
                    "t_ns": frame.get("t_ns"),
                })
                episode_frames += 1
                exported_frames += 1
            if episode_frames < 2:
                raise DatasetError(f"episode {episode.episode_id} has <2 exported frames")
            ds.save_episode()
        ds.finalize()

        info_path = tmp_root / "meta" / "info.json"
        info = json.loads(info_path.read_text(encoding="utf-8"))
        if int(info.get("total_episodes", -1)) != len(selected):
            raise DatasetError("LeRobot episode count does not match the native dataset")
        if int(info.get("total_frames", -1)) != exported_frames:
            raise DatasetError("LeRobot frame count does not match the export")

        sidecar = tmp_root / "jcheng"
        sidecar.mkdir()
        write_jsonl(sidecar / "episode-map.jsonl", frame_map)
        (sidecar / "provenance.json").write_text(
            (source / "provenance.json").read_text(encoding="utf-8"), encoding="utf-8"
        )
        if validate_source:
            if report is None:
                report = validate_dataset(source).to_dict()
            (sidecar / "quality.json").write_text(
                json.dumps(report, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        state = manifest.get("state") if isinstance(manifest.get("state"), dict) else {}
        truth_source = state.get("truth_source")
        summary = report.get("summary") if report else {}
        training_qualified = summary.get("usable_for_training") is True
        qc_qualified = summary.get("usable_for_qc") is True
        independent_measurement: bool | None = None
        if report:
            checks = report.get("checks", [])
            measurement_problem = any(
                check.get("id") in {"DQ-P02", "DQ-P07"} and check.get("status") != "pass"
                for check in checks
            )
            independent_measurement = bool(
                truth_source == "bus_read"
                and summary.get("errors") == 0
                and not measurement_problem
            )
        export_record = {
            "schema": "jcheng.lerobot-export.v1",
            "lerobot_version": _lerobot_version(),
            "codebase_version": info.get("codebase_version"),
            "source": {
                "dataset_id": reader.dataset_id,
                "root_sha256": qc_root or "sha256:" + root_hash(source),
            },
            "truth_source": truth_source,
            "independent_measurement": independent_measurement,
            "training_admission": (
                "qualified" if training_qualified
                else "pending" if report else "unknown"
            ),
            "qc_admission": (
                ("qc_only" if qc_qualified and not training_qualified
                 else "qualified" if qc_qualified else "blocked")
                if report else "unknown"
            ),
            "fps": fps,
            "mode": mode,
            "include_images": include_images,
            "sample_policy": sample_policy,
            "repo_id": repo_id or f"local/{reader.dataset_id}",
            "episodes": [episode.episode_id for episode in selected],
            "source_validated": validate_source,
            "dropped_frames": dropped,
            "time_compression": (
                exported_frames / native_frames if native_frames else 0.0
            ),
            "feature_map": feature_rename_map(features),
            "episode_map": "jcheng/episode-map.jsonl",
            "episode_map_rows": len(frame_map),
            "episode_map_sha256": "sha256:" + file_sha256(sidecar / "episode-map.jsonl"),
        }
        if selection is not None:
            export_record["qc_selection_sha256"] = selection.sha256
        (sidecar / "export.json").write_text(
            json.dumps(export_record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        (sidecar / "info.sha256").write_text(
            file_sha256(info_path) + "  meta/info.json\n", encoding="utf-8"
        )
        if qc_root is not None:
            if report["dataset"]["root_sha256"] != qc_root:
                raise DatasetError("QC validation reported a different dataset snapshot")
            if _qc_root_sha256(source) != qc_root:
                raise DatasetError("QC source root hash changed during export")
            if out.exists() or out.is_symlink():
                raise DatasetError(f"output already exists: {out}")
        try:
            tmp_root.rename(out)
        except OSError as exc:
            if qc_root is not None:
                raise DatasetError(f"could not publish QC export to {out}: {exc}") from exc
            if out.exists() or out.is_symlink():
                raise DatasetError(f"output already exists: {out}") from exc
            raise
        return ExportResult(
            root=out,
            dataset_id=reader.dataset_id,
            episodes=len(selected),
            frames=exported_frames,
            dropped_frames=dropped,
            lerobot_version=_lerobot_version(),
            episode_ids=tuple(episode.episode_id for episode in selected),
        )
    finally:
        if tmp_parent.exists():
            shutil.rmtree(tmp_parent, ignore_errors=True)


def _select_episodes(
    available: list[Episode], episodes: list[str] | None
) -> list[Episode]:
    """Return *available* in the requested order, or all episodes when unset."""

    if episodes is None:
        return available
    wanted = [str(episode_id) for episode_id in episodes]
    if not wanted:
        raise DatasetError("episode selection is empty")
    if len(set(wanted)) != len(wanted):
        raise DatasetError("episode selection contains duplicates")
    by_id = {episode.episode_id: episode for episode in available}
    missing = [episode_id for episode_id in wanted if episode_id not in by_id]
    if missing:
        raise DatasetError(f"unknown episodes: {', '.join(missing)}")
    return [by_id[episode_id] for episode_id in wanted]
