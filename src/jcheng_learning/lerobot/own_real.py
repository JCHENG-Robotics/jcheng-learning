"""Import an operator-recorded LeRobot v3 dataset as ``own-real``.

The capture stack stores six joints normalized to ``RANGE_M100_100`` over the
PiPER plugin calibration and the gripper normalized to ``RANGE_0_100`` over the
configured stroke. This module converts to the SI spaces declared by the profile
(rad / m), keeps requests and derived observations separate, and records the
calibration, operator session, authorization reference and truth source that
the M1 validator requires for ``own-real``.

The LeRobot v3 export uses ``videos/<feature>`` streams; each episode row in
``meta/episodes`` names the video file and the timestamp window. Frames are
decoded with the optional ``av`` dependency; a missing decoder is a dependency
error, never a silent image-less dataset.
"""

from __future__ import annotations

import hashlib
import json
import math
from contextlib import closing
from pathlib import Path
from typing import Any

from ..errors import DatasetError
from ..io.jsonl import write_jsonl
from ..io.hashing import file_sha256
from ..native.writer import NativeDatasetWriter
from ..profiles import load_profile
from ..provenance import now_iso, software_block
from .frame_mapping import FrameMapper, episode_video_rows, mapping_params
from .session_mapping import JOINT_NAMES, MAPPING_FILE, load_mapping
from .v3_reader import LeRobotV3Reader

SOURCE_CLASS = "own-real"


def _strip_pos(name: str) -> str:
    return name.removesuffix(".pos")


def _calibration_block(
    calibration: dict[str, tuple[float, float]],
    gripper_stroke_m: float,
    source: str,
) -> list[dict[str, Any]]:
    block: list[dict[str, Any]] = []
    for name in JOINT_NAMES:
        lower, upper = calibration[name]
        block.append(
            {
                "id": f"piper_plugin_{name}",
                "kind": "joint_range_m100_100",
                "joint": name,
                "unit": "deg",
                "min": lower,
                "max": upper,
                "source": source,
            }
        )
    block.append(
        {
            "id": "piper_gripper_stroke",
            "kind": "gripper_range_0_100",
            "joint": "gripper",
            "unit": "m",
            "min": 0.0,
            "max": gripper_stroke_m,
            "source": source,
        }
    )
    return block


def _to_radians(value: float, lower: float, upper: float) -> float:
    if not -100 <= value <= 100:
        raise DatasetError(f"joint value {value:+.2f} is not m100_100")
    degrees = lower + (value + 100.0) / 200.0 * (upper - lower)
    return math.radians(degrees)


def _to_meters(value: float, stroke_m: float) -> float:
    if not 0 <= value <= 100:
        raise DatasetError(f"gripper value {value:+.2f} is not 0..100")
    return max(0.0, min(stroke_m, value / 100.0 * stroke_m))


def _history(path: Path | None, files_digest: str) -> list[dict[str, Any]]:
    if path is None:
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DatasetError(f"cannot read source history: {exc}") from exc
    if not isinstance(data, dict) or data.get("files_sha256") != files_digest:
        raise DatasetError("source history does not match input files")
    entries = data.get("transformations")
    if not isinstance(entries, list) or not entries:
        raise DatasetError("source history requires transformations")
    for step in entries:
        if (not isinstance(step, dict) or not isinstance(step.get("params"), dict)
                or not isinstance(step.get("input"), dict)
                or not all(isinstance(step.get(k), str) and step[k].strip()
                           for k in ("operation", "tool", "version"))):
            raise DatasetError("invalid source history step")
    return entries


def import_own_real_v3(
    *,
    source: Path,
    profile_id: str,
    out: Path,
    operator_session_id: str,
    authorization_ref: str,
    license: str | None = None,
    consent: str | None = None,
    session_mapping: Path | None = None,
    mapping_sha256: str | None = None,
    task_override: str | None = None,
    outcome: str = "unknown",
    include_images: bool = True,
    dedup_images: bool = False,
    source_history: Path | None = None,
    image_workers: int = 1,
    created_at: str | None = None,
    dataset_id: str | None = None,
) -> tuple[Path, str]:
    if not operator_session_id.strip():
        raise DatasetError("own-real import requires --operator-session-id")
    if not authorization_ref.strip():
        raise DatasetError("own-real import requires --authorization-ref")
    reader = LeRobotV3Reader(source)
    profile = load_profile(profile_id)
    state_names = [_strip_pos(name) for name in reader.state_names]
    action_names = [_strip_pos(name) for name in reader.action_names]
    if state_names != list(profile.state_space().names):
        raise DatasetError(
            f"state names differ: source={state_names} "
            f"profile={profile.state_space().names}"
        )
    if action_names != list(profile.action_space().names):
        raise DatasetError(
            f"action names differ: source={action_names} "
            f"profile={profile.action_space().names}"
        )
    if include_images:
        if not reader.video_keys and not reader.image_keys:
            raise DatasetError("source has no image/video features")
        if reader.image_keys:
            raise DatasetError(
                "embedded image features are not supported for own-real; "
                "expected video features"
            )
        for camera in profile.cameras:
            if f"observation.images.{camera.key}" not in reader.video_keys:
                raise DatasetError(
                    f"profile camera {camera.key!r} has no matching video feature"
                )
    video_rows = episode_video_rows(source)
    created = created_at or now_iso()
    safe_id = dataset_id or f"own-real-{profile.id}-{created[:10]}-000001"
    if (out / safe_id).resolve().is_relative_to(source.resolve()):
        raise DatasetError("output must be outside the source dataset")
    files, files_digest = _files_digest(source)
    history = _history(source_history, files_digest)
    if sorted(video_rows) != list(range(reader.total_episodes)):
        raise DatasetError("session mapping requires contiguous zero-based episodes")
    bound = load_mapping(
        session_mapping, mapping_sha256, profile=profile.id, operator=operator_session_id,
        source=source.name, digest=files_digest, history=history, count=reader.total_episodes,
    )
    calibration, gripper_stroke_m = bound.ranges, bound.stroke
    software = software_block()
    params = {
        **mapping_params(dedup_images),
        "profile": profile.id,
        **bound.params,
        "include_images": include_images,
        "measurements": "derived from LeRobot observation.state in SI units",
        "action_receipt": "unknown",
        "task_override": task_override,
        "outcome_fallback": outcome,
        "outcome_source": "episode outcome when present, otherwise fallback",
        "history_source": "supplied" if history else "unavailable",
    }
    conversion = {"params": params}
    for step in [*history, conversion]:
        digest = hashlib.sha256(json.dumps(
            step["params"], sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()).hexdigest()
        if "params_sha256" in step and step["params_sha256"] != "sha256:" + digest:
            raise DatasetError("source history parameter digest mismatch")
        step["params_sha256"] = "sha256:" + digest
    writer = NativeDatasetWriter(
        out,
        safe_id,
        SOURCE_CLASS,
        profile,
        fps=reader.fps,
        created_at=created,
        clock_source="lerobot",
        state_truth="unknown",
        truth_source="source_dataset",
        operator_session_id=operator_session_id,
        capture={
            "method": "recording",
            "operator_session_id": operator_session_id,
            "authorization_ref": authorization_ref,
            "started_at": None,
            "ended_at": None,
        },
        calibration=_calibration_block(calibration, gripper_stroke_m, params["calibration"]),
        license_block={
            "dataset": license or "internal",
            "consent": consent,
            "redistribution": "none",
        },
        origin={
            "kind": "operator-recording",
            "public": False,
            "tool": "piper_web/lerobot",
        },
        software=software,
        upstream={
            "repo_id": source.name,
            "revision": files_digest,
            "splits": reader.info.get("splits"),
            "files": files,
            "files_sha256": files_digest,
        },
        transformations=[
            *history,
            {
                "tool": "jcheng-dataset",
                "version": software["jcheng_learning"],
                "at": created,
                "operation": "import-own-real-lerobot-v3",
                "input": {"dataset_id": source.name, "files_sha256": files_digest},
                **conversion,
            },
        ],
        include_images=include_images,
    )

    (writer.root / MAPPING_FILE).write_bytes(bound.raw)
    cameras = [camera.key for camera in profile.cameras] if include_images else []
    start_ns = 1_000_000_000
    frame_count = 0
    with closing(FrameMapper(source, cameras, reader.fps)) as mapper, writer.image_workers(image_workers):
        for episode in reader.episodes():
            row = video_rows.get(episode.episode_index)
            if row is None:
                raise DatasetError(
                    f"episode {episode.episode_index}: no meta/episodes row"
                )
            task = (
                task_override
                or (episode.tasks[0] if episode.tasks else "")
                or "own-real episode"
            )
            label = row.get("outcome") or "unknown"
            if label != "unknown" and outcome not in ("unknown", label):
                raise DatasetError("outcome conflicts with source episode label")
            writer.begin_episode(
                f"ep_{episode.episode_index:04d}",
                task,
                outcome=label if label != "unknown" else outcome,
                start_ns=start_ns,
            )
            measurements = []
            mapping = []
            for frame, images, source_row in mapper.map_episode(episode.frames, row, start_ns):
                values = list(frame.state)
                joints = [
                    _to_radians(values[index], *calibration[name])
                    for index, name in enumerate(JOINT_NAMES)
                ]
                state = joints + [_to_meters(values[6], gripper_stroke_m)]
                action_values = list(frame.action)
                action = [
                    _to_radians(action_values[index], *calibration[name])
                    for index, name in enumerate(JOINT_NAMES)
                ] + [_to_meters(action_values[6], gripper_stroke_m)]
                t_ns = source_row["t_ns"]
                writer.add_frame(t_ns=t_ns, state=state, action=action, images=images)
                mapping.append(source_row)
                measurements.append({
                    "t_ns": t_ns,
                    "source_index": frame.index,
                    "source": "lerobot.observation.state",
                    "independent": False,
                    "values": state,
                    "units": list(profile.state_space().units),
                })
            writer.end_episode()
            episode_dir = writer.root / "episodes" / f"ep_{episode.episode_index:04d}"
            write_jsonl(episode_dir / "source_frames.jsonl", mapping)
            write_jsonl(episode_dir / "measurements.jsonl", measurements)
            frame_count += len(mapping)
    if frame_count != reader.total_frames or len(video_rows) != reader.total_episodes:
        raise DatasetError("input frame or episode count mismatch")
    if _files_digest(source)[1] != files_digest:
        raise DatasetError("source changed during import")
    if (writer.root / MAPPING_FILE).read_bytes() != bound.raw:
        raise DatasetError("session mapping changed during import")
    digest = writer.finalize()
    return writer.root, digest


def _files_digest(root: Path) -> tuple[list[dict[str, str]], str]:
    files = []
    aggregate = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise DatasetError(f"source symlink: {path}")
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        digest = file_sha256(path)
        files.append({"path": rel, "sha256": "sha256:" + digest})
        aggregate.update(rel.encode("utf-8"))
        aggregate.update(bytes.fromhex(digest))
    return files, "sha256:" + aggregate.hexdigest()
