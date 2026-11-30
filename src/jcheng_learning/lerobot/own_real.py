"""Import an operator-recorded LeRobot v3 dataset as ``own-real``.

The capture stack stores six joints normalized to ``RANGE_M100_100`` over the
PiPER plugin calibration and the gripper normalized to ``RANGE_0_100`` over the
measured stroke. This module converts to the SI spaces declared by the profile
(rad / m), keeps commanded and measured values separate, and records the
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
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..errors import DatasetError, DependencyError
from ..io.hashing import file_sha256
from ..native.writer import NativeDatasetWriter
from ..profiles import load_profile
from ..provenance import now_iso, software_block
from .v3_reader import LeRobotV3Reader

SOURCE_CLASS = "own-real"
JOINT_NAMES = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")
# lerobot_robot_piper.piper_follower MotorCalibration, converted to degrees.
DEFAULT_CALIBRATION_DEG = {
    "joint1": (-150.0, 150.0),
    "joint2": (0.0, 180.0),
    "joint3": (-170.0, 0.0),
    "joint4": (-100.0, 100.0),
    "joint5": (-65.0, 65.0),
    "joint6": (-100.0, 130.0),
}
# follower_speed.py GRIPPER_RANGE_MAX = 99500 (0.0995 m), 2026-11-19.
DEFAULT_GRIPPER_STROKE_M = 0.0995
VIDEO_PREFIX = "videos/"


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
    if not -100.5 <= value <= 100.5:
        raise DatasetError(f"joint value {value:+.2f} is not m100_100")
    degrees = lower + (value + 100.0) / 200.0 * (upper - lower)
    return math.radians(degrees)


def _to_meters(value: float, stroke_m: float) -> float:
    if not -0.5 <= value <= 100.5:
        raise DatasetError(f"gripper value {value:+.2f} is not 0..100")
    return max(0.0, min(stroke_m, value / 100.0 * stroke_m))


def _episode_video_rows(source: Path) -> dict[int, dict[str, Any]]:
    files = sorted((source / "meta" / "episodes").rglob("*.parquet"))
    if not files:
        raise DatasetError(f"{source}: no meta/episodes/*.parquet")
    table = pa.concat_tables([pq.read_table(path) for path in files])
    rows = table.to_pylist()
    return {int(row["episode_index"]): row for row in rows}


class _VideoFrameReader:
    """Decode frames on demand from one LeRobot v3 video stream."""

    def __init__(self, path: Path) -> None:
        try:
            import av
        except ImportError as exc:  # pragma: no cover - dependency boundary
            raise DependencyError(
                "video decoding needs the optional [video] extra (av)"
            ) from exc
        self._av = av
        self.path = path
        self._container = None
        self._stream = None
        self._current = None
        self._current_t = -1.0
        self._frames: Any = None

    def _open(self) -> None:
        self._container = self._av.open(str(self.path))
        self._stream = self._container.streams.video[0]
        self._frames = self._container.decode(self._stream)

    def frame_at(self, t_s: float) -> np.ndarray:
        if self._container is None:
            self._open()
        assert self._frames is not None and self._stream is not None
        while self._current is None or self._current_t < t_s - 1e-6:
            try:
                frame = next(self._frames)
            except StopIteration as exc:
                raise DatasetError(
                    f"{self.path}: video ended before {t_s:.3f}s"
                ) from exc
            self._current = frame
            self._current_t = float(frame.pts * self._stream.time_base)
        return self._current.to_ndarray(format="rgb24")

    def close(self) -> None:
        if self._container is not None:
            self._container.close()
            self._container = None
            self._stream = None
            self._frames = None


def _video_path(
    source: Path, feature_key: str, chunk_index: int, file_index: int
) -> Path:
    return (
        source
        / "videos"
        / feature_key
        / f"chunk-{chunk_index:03d}"
        / f"file-{file_index:03d}.mp4"
    )


def import_own_real_v3(
    *,
    source: Path,
    profile_id: str,
    out: Path,
    operator_session_id: str,
    authorization_ref: str,
    license: str | None = None,
    consent: str | None = None,
    calibration_deg: dict[str, tuple[float, float]] | None = None,
    gripper_stroke_m: float = DEFAULT_GRIPPER_STROKE_M,
    task_override: str | None = None,
    outcome: str = "unknown",
    include_images: bool = True,
    dedup_images: bool = False,
    created_at: str | None = None,
    dataset_id: str | None = None,
) -> tuple[Path, str]:
    if not operator_session_id.strip():
        raise DatasetError("own-real import requires --operator-session-id")
    if not authorization_ref.strip():
        raise DatasetError("own-real import requires --authorization-ref")
    calibration = calibration_deg or DEFAULT_CALIBRATION_DEG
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
    video_rows = _episode_video_rows(source)
    created = created_at or now_iso()
    safe_id = dataset_id or f"own-real-{profile.id}-{created[:10]}-000001"
    files, files_digest = _files_digest(source)
    writer = NativeDatasetWriter(
        out,
        safe_id,
        SOURCE_CLASS,
        profile,
        fps=reader.fps,
        created_at=created,
        state_truth="measured",
        truth_source="bus_read",
        operator_session_id=operator_session_id,
        capture={
            "method": "recording",
            "operator_session_id": operator_session_id,
            "authorization_ref": authorization_ref,
            "started_at": created,
            "ended_at": created,
        },
        calibration=_calibration_block(calibration, gripper_stroke_m, str(source)),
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
        software=software_block(),
        upstream={
            "repo_id": "local",
            "revision": "local",
            "files": files,
            "files_sha256": files_digest,
        },
        transformations=[
            {
                "tool": "jcheng-dataset",
                "version": software_block()["jcheng_learning"],
                "at": created,
                "operation": "import-own-real-lerobot-v3",
                "input": {"files_sha256": files_digest},
                "params": {
                    "profile": profile.id,
                    "calibration": "piper_plugin_m100_100",
                    "gripper_stroke_m": gripper_stroke_m,
                    "include_images": include_images,
                    "dedup_images": dedup_images,
                },
            }
        ],
        include_images=include_images,
    )

    video_readers: dict[tuple[str, int, int], _VideoFrameReader] = {}
    start_ns = 1_000_000_000
    try:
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
            writer.begin_episode(
                f"ep_{episode.episode_index:04d}",
                task,
                outcome=outcome,
                start_ns=start_ns,
            )
            measured: list[tuple[int, list[float]]] = []
            previous_hashes: dict[str, str] = {}
            kept = 0
            first_timestamp = episode.frames[0].timestamp
            for frame in episode.frames:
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
                t_ns = (
                    start_ns + round(kept / reader.fps * 1e9)
                    if dedup_images
                    else start_ns
                    + round((frame.timestamp - first_timestamp) * 1e9)
                )
                images: dict[str, tuple[np.ndarray, int]] = {}
                if include_images:
                    for camera in profile.cameras:
                        feature = f"observation.images.{camera.key}"
                        chunk = int(row[f"videos/{feature}/chunk_index"])
                        file_index = int(row[f"videos/{feature}/file_index"])
                        start_s = float(row[f"videos/{feature}/from_timestamp"])
                        key = (feature, chunk, file_index)
                        decoder = video_readers.get(key)
                        if decoder is None:
                            path = _video_path(source, feature, chunk, file_index)
                            if not path.is_file():
                                raise DatasetError(f"missing video {path}")
                            decoder = _VideoFrameReader(path)
                            video_readers[key] = decoder
                        pixels = decoder.frame_at(start_s + frame.timestamp)
                        images[camera.key] = (pixels, t_ns)
                if dedup_images and images:
                    hashes = {
                        camera: hashlib.sha256(pixels.tobytes()).hexdigest()
                        for camera, (pixels, _) in images.items()
                    }
                    if any(
                        previous_hashes.get(camera) == digest
                        for camera, digest in hashes.items()
                    ):
                        continue
                    previous_hashes.update(hashes)
                measured.append((t_ns, state))
                writer.add_frame(
                    t_ns=t_ns,
                    state=state,
                    action=action,
                    images=images,
                    truth="measured",
                )
                kept += 1
            writer.end_episode()
            episode_dir = (
                writer.root / "episodes" / f"ep_{episode.episode_index:04d}"
            )
            with (episode_dir / "measurements.jsonl").open(
                "w", encoding="utf-8"
            ) as handle:
                for t_ns, positions in measured:
                    handle.write(
                        json.dumps(
                            {
                                "t_ns": t_ns,
                                "source": "GetBusServoState",
                                "positions_rad": positions,
                                "latency_ms": None,
                            },
                            separators=(",", ":"),
                        )
                        + "\n"
                    )
    finally:
        for decoder in video_readers.values():
            decoder.close()
    digest = writer.finalize()
    return writer.root, digest


def _files_digest(root: Path) -> tuple[list[dict[str, str]], str]:
    import hashlib

    files = []
    aggregate = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        digest = file_sha256(path)
        files.append({"path": rel, "sha256": "sha256:" + digest})
        aggregate.update(rel.encode("utf-8"))
        aggregate.update(bytes.fromhex(digest))
    return files, "sha256:" + aggregate.hexdigest()
