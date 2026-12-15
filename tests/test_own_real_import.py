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
    repeat: tuple[str, ...] = CAMERAS,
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
                _image(episode, frame, camera, duplicate_frame if camera in repeat else None)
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
    assert manifest["timing"]["clock_source"] == "lerobot"
    assert manifest["state"]["truth"] == "unknown"
    assert manifest["state"]["truth_source"] == "source_dataset"
    assert manifest["state"]["units"] == ["rad"] * 6 + ["m"]
    first = (
        root / "episodes" / "ep_0000" / "measurements.jsonl"
    ).read_text(encoding="utf-8").splitlines()[0]
    payload = json.loads(first)
    assert payload["source"] == "lerobot.observation.state"
    assert payload["independent"] is False
    assert payload["units"] == ["rad"] * 6 + ["m"]
    assert payload["values"] == next(NativeDatasetReader(root).episodes()).frames[0]["observation"]["state"]
    assert "positions_rad" not in payload
    _assert_unverified(root)


def _assert_unverified(root, *, repeats=False):
    report = validate_dataset(root).to_dict()
    assert report["summary"]["result"] == "inconclusive"
    assert not report["summary"]["usable_for_training"]
    problems = {c["id"]: c["status"] for c in report["checks"]
                if c["status"] not in {"pass", "skip"}}
    expected = {"DQ-P07": "inconclusive"}
    if repeats:
        expected["DQ-I08"] = "fail"
    assert problems == expected


def _mapping(episode):
    return [json.loads(line) for line in
            (episode.directory / "source_frames.jsonl").read_text().splitlines()]


@pytest.mark.parametrize(("repeat", "legacy"), [
    ((), False), (("top",), True), (("left_wrist",), False), (CAMERAS, True),
])
def test_video_row_mapping(tmp_path, repeat, legacy):
    source = _write_v3(tmp_path / "source", with_videos=True, duplicate_frame=1, repeat=repeat)
    root, _ = _import(source, tmp_path, dedup_images=legacy, image_workers=2)
    reader = NativeDatasetReader(root)
    assert reader.provenance["capture"]["started_at"] is None
    params = reader.provenance["transformations"][-1]["params"]
    assert params["dedup_images"] is False
    assert params["legacy_dedup_requested"] is legacy
    episodes = list(reader.episodes())
    assert len(episodes) == EPISODES
    for i, episode in enumerate(episodes):
        assert len(episode.frames) == FRAMES
        assert episode.frames[0]["action"] != episode.frames[1]["action"]
        for j, (row, frame) in enumerate(zip(_mapping(episode), episode.frames, strict=True)):
            assert row["frame_index"] == row["source_frame_index"] == j
            assert row["source_episode_index"] == i
            assert row["source_index"] == i * FRAMES + j
            assert row["source_timestamp_s"] == float(np.float32(j / FPS))
            assert row["physical_capture_ns"] is None
            assert row["t_ns"] == frame["t_ns"] == 10**9 + round(row["source_timestamp_s"] * 1e9)
            assert set(row["cameras"]) == set(CAMERAS)
            for name, camera in row["cameras"].items():
                num, den = camera["time_base"]
                assert camera["pts"] * num / den == pytest.approx((i * FRAMES + j) / FPS)
                assert camera["duplicate"] is (i == 0 and j == 1 and name in repeat)
                assert episode.image(j, name).shape == (HEIGHT, WIDTH, 3)
    _assert_unverified(root, repeats=bool(repeat))


def test_nonuniform_and_nonzero_source_time(tmp_path):
    source = _write_v3(tmp_path / "source", with_videos=False)
    file = source / "data/chunk-000/file-000.parquet"
    table = pq.read_table(file)
    stamps = [2.0, 2.21, 2.39, 2.6] * EPISODES
    pq.write_table(table.set_column(2, "timestamp", pa.array(stamps)), file)
    root, _ = _import(source, tmp_path, include_images=False, dedup_images=True)
    first = next(NativeDatasetReader(root).episodes())
    assert [r["source_timestamp_s"] for r in _mapping(first)] == stamps[:FRAMES]
    assert [f["t_ns"] for f in first.frames] == [1000000000, 1210000000, 1390000000, 1600000000]


def test_source_history_is_bound_and_labels_are_preserved(tmp_path):
    from jcheng_learning.lerobot.own_real import _files_digest

    source = _write_v3(tmp_path / "source", with_videos=False)
    file = source / "meta/episodes/chunk-000.parquet"
    table = pq.read_table(file).append_column("outcome", pa.array(["success", "failure"]))
    pq.write_table(table, file)
    history = tmp_path / "history.json"
    step = dict(tool="example", version="1", operation="trim", input={}, params={"start": 5})
    history.write_text(json.dumps(dict(files_sha256=_files_digest(source)[1], transformations=[step])))
    root, _ = _import(source, tmp_path, source_history=history, include_images=False)
    reader = NativeDatasetReader(root)
    assert [e.meta["outcome"] for e in reader.episodes()] == ["success", "failure"]
    assert reader.provenance["transformations"][0]["params"] == step["params"]
    with pytest.raises(DatasetError, match="already exists"):
        _import(source, tmp_path, include_images=False)
    with pytest.raises(DatasetError, match="conflicts"):
        _import(source, tmp_path / "bad", include_images=False, outcome="failure")
    (source / "changed").touch()
    with pytest.raises(DatasetError, match="history"):
        _import(source, tmp_path / "other", source_history=history, include_images=False)


def test_worker_error_cannot_seal_partial_dataset(tmp_path, monkeypatch):
    source = _write_v3(tmp_path / "source", with_videos=True)
    def fail(*args):
        raise OSError("encoder failed")
    monkeypatch.setattr("jcheng_learning.native.writer.write_rgb", fail)
    with pytest.raises(OSError, match="encoder failed"):
        _import(source, tmp_path, image_workers=2)
    assert not list(tmp_path.rglob("SHA256SUMS"))


def test_parallel_checks_match_and_reject_resigned_camera_metadata(tmp_path):
    from jcheng_learning.io.hashing import write_sha256sums
    from jcheng_learning.io.jsonl import write_jsonl

    source = _write_v3(tmp_path / "source", with_videos=True, duplicate_frame=1)
    root, _ = _import(source, tmp_path)
    serial = validate_dataset(root).to_dict()
    parallel = validate_dataset(root, workers=2).to_dict()
    for payload in (serial, parallel):
        del payload["run"]
    assert serial == parallel
    first = next(NativeDatasetReader(root).episodes())
    rows = _mapping(first)
    rows[1]["cameras"]["top"]["duplicate"] = False
    write_jsonl(first.directory / "source_frames.jsonl", rows)
    write_sha256sums(root)
    report = validate_dataset(root, workers=2).to_dict()
    assert any(c["id"] == "DQ-P03" and "repeat flag" in c["message"] for c in report["checks"])
    assert report["summary"]["result"] == "fail"


@pytest.mark.parametrize(("file", "field", "value"), [
    ("source_frames", "source_index", True),
    ("source_frames", "source_timestamp_s", 9.0),
    ("source_frames", "physical_capture_ns", 1000000000),
    ("measurements", "independent", True),
    ("measurements", "source", "GetBusServoState"),
])
def test_rejects_resigned_inconsistent_sidecars(tmp_path, file, field, value):
    from jcheng_learning.io.hashing import write_sha256sums
    from jcheng_learning.io.jsonl import write_jsonl

    source = _write_v3(tmp_path / "source", with_videos=False)
    root, _ = _import(source, tmp_path, include_images=False)
    path = root / "episodes" / "ep_0001" / f"{file}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[1][field] = value
    write_jsonl(path, rows)
    write_sha256sums(root)
    report = validate_dataset(root).to_dict()
    assert report["summary"]["result"] == "fail"
    assert any(c["id"] == "DQ-P03" and c["status"] == "fail" for c in report["checks"])


@pytest.mark.parametrize("workers", [1, 2])
def test_validation_reports_non_object_final_transformation(tmp_path, workers):
    from jcheng_learning.io.hashing import write_sha256sums

    source = _write_v3(tmp_path / "source", with_videos=False)
    root, _ = _import(source, tmp_path, include_images=False)
    path = root / "provenance.json"
    provenance = json.loads(path.read_text())
    provenance["transformations"][-1] = None
    path.write_text(json.dumps(provenance))
    write_sha256sums(root)

    report = validate_dataset(root, workers=workers).to_dict()
    assert report["summary"]["result"] == "fail"
    assert any(
        check["id"] == "DQ-P03"
        and check["status"] == "fail"
        and "final transformation must be an object" in check["message"]
        for check in report["checks"]
    )


def test_source_count_drift_and_regressing_clock_are_not_sealed(tmp_path):
    source = _write_v3(tmp_path / "source", with_videos=False)
    path = source / "data/chunk-000/file-000.parquet"
    table = pq.read_table(path)
    pq.write_table(table.slice(0, 7), path)
    with pytest.raises(DatasetError, match="row count"):
        _import(source, tmp_path / "short", include_images=False)
    pq.write_table(table.set_column(2, "timestamp", pa.array([0.0, 0.1, 0.1, 0.4] * 2)), path)
    with pytest.raises(DatasetError, match="increase"):
        _import(source, tmp_path / "clock", include_images=False, dedup_images=True)
    assert not list(tmp_path.rglob("SHA256SUMS"))


def test_legacy_copied_state_cannot_establish_bus_evidence(tmp_path):
    import subprocess
    import sys

    import yaml
    from jcheng_learning.formal import _check_dataset
    from jcheng_learning.io.hashing import write_sha256sums
    from jcheng_learning.io.jsonl import write_jsonl
    from jcheng_learning.replay.offline_replay import replay_observation

    source = _write_v3(tmp_path / "source", with_videos=False)
    root, _ = _import(source, tmp_path, include_images=False)
    reader = NativeDatasetReader(root)
    manifest = reader.manifest
    manifest["state"].update(truth="measured", truth_source="bus_read")
    (root / "dataset.yaml").write_text(yaml.safe_dump(manifest))
    history = reader.provenance
    history["transformations"][-1]["params"] = {"dedup_images": True}
    history["transformations"][-1].pop("params_sha256")
    (root / "provenance.json").write_text(json.dumps(history))
    for episode in reader.episodes():
        (episode.directory / "source_frames.jsonl").unlink()
        for frame in episode.frames:
            frame["observation"]["truth"] = "measured"
        write_jsonl(episode.directory / "frames.jsonl", list(episode.frames))
        write_jsonl(episode.directory / "measurements.jsonl", [
            dict(t_ns=f["t_ns"], source="GetBusServoState", positions_rad=f["observation"]["state"])
            for f in episode.frames
        ])
    write_sha256sums(root)
    _assert_unverified(root)
    assert replay_observation(root).state_measurement_max_abs_diff is None
    script = Path(__file__).resolve().parents[1] / "scripts/dtc_batch_replay.py"
    result = subprocess.run(
        [sys.executable, str(script), "--dataset", str(root)],
        check=True,
        capture_output=True,
        text=True,
    )
    report = json.loads(result.stdout)
    assert report["episodes_replayed"] == 2
    assert report["max_state_reconstruction_error"] is None
    config = dict(dataset=dict(dataset_id=root.name, source_class="own-real",
                               profile="piper_x", root_sha256="sha256:" + reader.root_hash))
    with pytest.raises(DatasetError, match="independent bus"):
        _check_dataset(config, root, verify=True)


def test_video_file_rollover_releases_old_decoder(tmp_path):
    from contextlib import closing
    from shutil import copyfile

    from jcheng_learning.lerobot.frame_mapping import FrameMapper, episode_video_rows
    from jcheng_learning.lerobot.v3_reader import LeRobotV3Reader

    source = _write_v3(tmp_path / "source", with_videos=True)
    folder = source / "videos/observation.images.top/chunk-000"
    copyfile(folder / "file-000.mp4", folder / "file-001.mp4")
    meta = episode_video_rows(source)
    meta[1]["videos/observation.images.top/file_index"] = 1
    first, second = LeRobotV3Reader(source).episodes()
    with closing(FrameMapper(source, ["top"], FPS)) as mapper:
        list(mapper.map_episode(first.frames, meta[0], 0))
        previous = mapper.active["top"]
        rows = list(mapper.map_episode(second.frames, meta[1], 0))
        assert previous._container is None and previous._current is None
        assert rows[0][2]["cameras"]["top"]["path"].endswith("file-001.mp4")
        assert not rows[0][2]["cameras"]["top"]["duplicate"]
        with pytest.raises(DatasetError, match="overlapping"):
            list(mapper.map_episode(first.frames, meta[0], 0))
