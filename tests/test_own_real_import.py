"""Own-real LeRobot v3 import: conversion, provenance and video decode."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from jcheng_learning.errors import DatasetError
from jcheng_learning.lerobot.own_real import (
    DEFAULT_GRIPPER_STROKE_M,
    _to_meters,
    _to_radians,
    import_own_real_v3,
)
from jcheng_learning.native import NativeDatasetReader
from jcheng_learning.validate import validate_dataset

FPS = 5
FRAMES = 4
EPISODES = 2
WIDTH = 640
HEIGHT = 480
CAMERAS = ("top", "left_wrist")
JOINT_NAMES = (
    "joint1.pos",
    "joint2.pos",
    "joint3.pos",
    "joint4.pos",
    "joint5.pos",
    "joint6.pos",
    "gripper.pos",
)


def _values(episode: int, frame: int) -> list[float]:
    return [
        -20.0 + 5.0 * frame,
        0.0,
        0.0,
        2.0 * frame,
        -2.0 * frame,
        1.0 * frame,
        10.0 * frame,
    ]


def _image(episode: int, frame: int, camera: str, duplicate_frame: int | None) -> np.ndarray:
    if duplicate_frame is not None and episode == 0 and frame == duplicate_frame:
        frame = 0
    x = np.arange(WIDTH, dtype=np.uint16)[None, :]
    y = np.arange(HEIGHT, dtype=np.uint16)[:, None]
    offset = 0 if camera == "top" else 1
    array = np.empty((HEIGHT, WIDTH, 3), dtype=np.uint16)
    array[:, :, 0] = (x + 17 * episode + 3 * frame) % 256
    array[:, :, 1] = (y + 29 * episode + 5 * frame + 11 * offset) % 256
    array[:, :, 2] = (x + y + 41 * episode + 7 * frame + 23 * offset) % 256
    return array.astype(np.uint8)


def _encode_video(path: Path, frames: list[np.ndarray]) -> None:
    av = pytest.importorskip("av")
    path.parent.mkdir(parents=True, exist_ok=True)
    container = av.open(str(path), mode="w")
    stream = container.add_stream("libx264", rate=FPS)
    stream.width, stream.height = WIDTH, HEIGHT
    stream.pix_fmt = "yuv420p"
    # Lossless, so an intentionally repeated image stays byte-identical after
    # decode and the dedup path sees the same hash.
    stream.options = {"qp": "0"}
    for array in frames:
        frame = av.VideoFrame.from_ndarray(array, format="rgb24")
        for packet in stream.encode(frame):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()


def _write_v3(
    root: Path,
    *,
    with_videos: bool,
    duplicate_frame: int | None = None,
) -> Path:
    root.mkdir(parents=True)
    (root / "meta" / "episodes").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)

    states = []
    actions = []
    timestamps = []
    frame_indexes = []
    episode_indexes = []
    indexes = []
    task_indexes = []
    index = 0
    for episode in range(EPISODES):
        for frame in range(FRAMES):
            values = _values(episode, frame)
            states.append(values)
            actions.append(values)
            timestamps.append(round(frame / FPS, 6))
            frame_indexes.append(frame)
            episode_indexes.append(episode)
            indexes.append(index)
            task_indexes.append(0)
            index += 1

    pq.write_table(
        pa.table(
            {
                "observation.state": pa.array(states, type=pa.list_(pa.float32())),
                "action": pa.array(actions, type=pa.list_(pa.float32())),
                "timestamp": pa.array(timestamps, type=pa.float32()),
                "frame_index": pa.array(frame_indexes, type=pa.int64()),
                "episode_index": pa.array(episode_indexes, type=pa.int64()),
                "index": pa.array(indexes, type=pa.int64()),
                "task_index": pa.array(task_indexes, type=pa.int64()),
            }
        ),
        root / "data" / "chunk-000" / "file-000.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "task_index": pa.array([0], type=pa.int64()),
                "task": pa.array(["own-real test"], type=pa.string()),
            }
        ),
        root / "meta" / "tasks.parquet",
    )

    episode_columns: dict[str, pa.Array] = {
        "episode_index": pa.array(list(range(EPISODES)), type=pa.int64()),
        "length": pa.array([FRAMES] * EPISODES, type=pa.int64()),
        "dataset_from_index": pa.array(
            [episode * FRAMES for episode in range(EPISODES)], type=pa.int64()
        ),
        "dataset_to_index": pa.array(
            [(episode + 1) * FRAMES for episode in range(EPISODES)], type=pa.int64()
        ),
        "tasks": pa.array([["own-real test"]] * EPISODES, type=pa.list_(pa.string())),
    }
    if with_videos:
        for camera in CAMERAS:
            feature = f"observation.images.{camera}"
            episode_columns[f"videos/{feature}/chunk_index"] = pa.array(
                [0] * EPISODES, type=pa.int64()
            )
            episode_columns[f"videos/{feature}/file_index"] = pa.array(
                [0] * EPISODES, type=pa.int64()
            )
            episode_columns[f"videos/{feature}/from_timestamp"] = pa.array(
                [episode * FRAMES / FPS for episode in range(EPISODES)],
                type=pa.float64(),
            )
            episode_columns[f"videos/{feature}/to_timestamp"] = pa.array(
                [(episode + 1) * FRAMES / FPS for episode in range(EPISODES)],
                type=pa.float64(),
            )
    pq.write_table(
        pa.table(episode_columns),
        root / "meta" / "episodes" / "chunk-000.parquet",
    )

    features: dict[str, dict[str, object]] = {
        "observation.state": {
            "dtype": "float32",
            "shape": [len(JOINT_NAMES)],
            "names": list(JOINT_NAMES),
        },
        "action": {
            "dtype": "float32",
            "shape": [len(JOINT_NAMES)],
            "names": list(JOINT_NAMES),
        },
    }
    for camera in CAMERAS:
        features[f"observation.images.{camera}"] = {
            "dtype": "video",
            "shape": [HEIGHT, WIDTH, 3],
            "names": ["height", "width", "channels"],
        }
    (root / "meta" / "info.json").write_text(
        json.dumps(
            {
                "codebase_version": "v3.0",
                "fps": FPS,
                "features": features,
                "total_episodes": EPISODES,
                "total_frames": EPISODES * FRAMES,
                "total_tasks": 1,
                "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
            }
        ),
        encoding="utf-8",
    )

    if with_videos:
        for camera in CAMERAS:
            frames = [
                _image(episode, frame, camera, duplicate_frame)
                for episode in range(EPISODES)
                for frame in range(FRAMES)
            ]
            _encode_video(
                root
                / "videos"
                / f"observation.images.{camera}"
                / "chunk-000"
                / "file-000.mp4",
                frames,
            )
    return root


def _import(root: Path, out: Path, **kwargs):
    options = {
        "source": root,
        "profile_id": "piper_x",
        "out": out,
        "operator_session_id": "test-session",
        "authorization_ref": "test-authorization",
        "license": "proprietary-owner",
        "consent": "owner-recorded",
        "dataset_id": "own-real-piper_x-test-000001",
        "created_at": "2026-01-01T00:00:00+08:00",
    }
    options.update(kwargs)
    return import_own_real_v3(**options)


def test_unit_conversions():
    assert _to_radians(-100.0, -150.0, 150.0) == pytest.approx(math.radians(-150.0))
    assert _to_radians(0.0, 0.0, 180.0) == pytest.approx(math.radians(90.0))
    assert _to_radians(100.0, -170.0, 0.0) == pytest.approx(0.0)
    with pytest.raises(DatasetError, match="m100_100"):
        _to_radians(101.0, 0.0, 180.0)
    assert _to_meters(0.0, DEFAULT_GRIPPER_STROKE_M) == 0.0
    assert _to_meters(100.0, DEFAULT_GRIPPER_STROKE_M) == pytest.approx(
        DEFAULT_GRIPPER_STROKE_M
    )
    with pytest.raises(DatasetError, match="0..100"):
        _to_meters(-1.0, DEFAULT_GRIPPER_STROKE_M)


def test_import_requires_session_and_authorization(tmp_path):
    source = _write_v3(tmp_path / "source", with_videos=False)
    with pytest.raises(DatasetError, match="operator-session-id"):
        _import(source, tmp_path / "out", operator_session_id="")
    with pytest.raises(DatasetError, match="authorization-ref"):
        _import(source, tmp_path / "out", authorization_ref="")


def test_import_without_images(tmp_path):
    source = _write_v3(tmp_path / "source", with_videos=False)
    root, digest = _import(source, tmp_path, include_images=False)

    assert root.name == "own-real-piper_x-test-000001"
    assert len(digest) == 64
    assert digest == NativeDatasetReader(root).root_hash
    import yaml

    manifest = yaml.safe_load((root / "dataset.yaml").read_text(encoding="utf-8"))
    assert manifest["state"]["truth"] == "measured"
    assert manifest["state"]["truth_source"] == "bus_read"
    assert manifest["state"]["units"] == ["rad"] * 6 + ["m"]
    first = (
        root / "episodes" / "ep_0000" / "measurements.jsonl"
    ).read_text(encoding="utf-8").splitlines()[0]
    payload = json.loads(first)
    assert payload["source"] == "GetBusServoState"
    assert len(payload["positions_rad"]) == len(JOINT_NAMES)

    report = validate_dataset(root).to_dict()
    assert report["summary"]["result"] == "pass", [
        (check["id"], check["status"], check["message"])
        for check in report["checks"]
        if check["status"] not in {"pass", "skip"}
    ]


def test_import_with_videos(tmp_path):
    pytest.importorskip("av")
    source = _write_v3(tmp_path / "source", with_videos=True)
    root, _ = _import(source, tmp_path)



    reader = NativeDatasetReader(root)
    first = list(reader.episodes())[0]
    assert first.image(0, "top").shape == (HEIGHT, WIDTH, 3)
    assert first.image(0, "left_wrist").shape == (HEIGHT, WIDTH, 3)
    report = validate_dataset(root).to_dict()
    assert report["summary"]["result"] == "pass", [
        (check["id"], check["status"], check["message"])
        for check in report["checks"]
        if check["status"] not in {"pass", "skip"}
    ]


def test_dedup_images_drops_repeated_frames(tmp_path):
    pytest.importorskip("av")
    source = _write_v3(tmp_path / "source", with_videos=True, duplicate_frame=1)
    root, _ = _import(source, tmp_path, dedup_images=True)



    reader = NativeDatasetReader(root)
    episodes = list(reader.episodes())
    assert [len(episode.frames) for episode in episodes] == [FRAMES - 1, FRAMES]
    stamps = [frame["t_ns"] for frame in episodes[0].frames]
    # Dropped frames are re-timed on the nominal grid, so the residual jitter
    # stays below the manifest threshold instead of inheriting capture gaps.
    assert stamps == [1_000_000_000, 1_200_000_000, 1_400_000_000]
    report = validate_dataset(root).to_dict()
    assert report["summary"]["result"] == "pass", [
        (check["id"], check["status"], check["message"])
        for check in report["checks"]
        if check["status"] not in {"pass", "skip"}
    ]
