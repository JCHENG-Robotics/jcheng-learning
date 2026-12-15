"""Legacy JCR-MMR-002 dual-arm profile and native import."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from jcheng_learning.errors import DatasetError
from jcheng_learning.lerobot.legacy_dualarm import _semantic_name, import_legacy_dualarm_v3
from jcheng_learning.native import NativeDatasetReader
from jcheng_learning.profiles import load_profile
from jcheng_learning.validate import validate_dataset

FPS = 5
FRAMES = 4
EPISODES = 2
WIDTH = 640
HEIGHT = 480
CAMERAS = ("front", "wrist_left", "wrist_right")

CANONICAL = (
    [f"left_joint{i}" for i in range(1, 8)]
    + ["left_gripper"]
    + [f"right_joint{i}" for i in range(1, 8)]
    + ["right_gripper"]
)

INTERLEAVED_STATE = (
    [f"robot_arm.arm_left_joint_{i:02d}" for i in range(1, 8)]
    + ["robot_gripper.left_gripper"]
    + [f"robot_arm.arm_right_joint_{i:02d}" for i in range(1, 8)]
    + ["robot_gripper.right_gripper"]
)
INTERLEAVED_ACTION = (
    [f"teleop_arm.teleop_arm_left_joint_{i:02d}" for i in range(1, 8)]
    + ["teleop_gripper.left_gripper"]
    + [f"teleop_arm.teleop_arm_right_joint_{i:02d}" for i in range(1, 8)]
    + ["teleop_gripper.right_gripper"]
)

GROUPED_STATE = (
    [f"robot_arm.left_arm_joint_{i}" for i in range(1, 8)]
    + [f"robot_arm.right_arm_joint_{i}" for i in range(1, 8)]
    + ["robot_gripper.left_gripper", "robot_gripper.right_gripper"]
)
GROUPED_ACTION = (
    [f"teleop_arm.left_arm_joint_{i}" for i in range(1, 8)]
    + [f"teleop_arm.right_arm_joint_{i}" for i in range(1, 8)]
    + ["teleop_gripper.left_gripper", "teleop_gripper.right_gripper"]
)

# B3 lerobot-jcr-mmr-002 feature names use the .pos suffix and the grouped order.
B3_FIELDS = (
    [f"left_arm_joint_{i}.pos" for i in range(1, 8)]
    + [f"right_arm_joint_{i}.pos" for i in range(1, 8)]
    + ["left_gripper.pos", "right_gripper.pos"]
)

BASE = {
    "left_joint1": 1.5,
    "left_joint2": 1.0,
    "left_joint3": -1.5,
    "left_joint4": 0.5,
    "left_joint5": 0.0,
    "left_joint6": 0.1,
    "left_joint7": 0.0,
    "left_gripper": 0.0,
    "right_joint1": -1.5,
    "right_joint2": 1.0,
    "right_joint3": 1.5,
    "right_joint4": 0.5,
    "right_joint5": 0.0,
    "right_joint6": 0.1,
    "right_joint7": 0.0,
    "right_gripper": 0.0,
}


def _values(episode: int, frame: int) -> list[float]:
    return [BASE[name] + 0.01 * frame + 0.02 * episode for name in CANONICAL]


def _legacy_order(values: list[float], names: list[str]) -> list[float]:
    # Build the layout by parsing the same suffix rules the importer uses.
    mapping = {
        "arm_left_joint": "left_joint",
        "arm_right_joint": "right_joint",
        "left_arm_joint": "left_joint",
        "right_arm_joint": "right_joint",
        "teleop_arm_left_joint": "left_joint",
        "teleop_arm_right_joint": "right_joint",
    }
    by_name = dict(zip(CANONICAL, values))
    result = []
    for name in names:
        leaf = name.removesuffix(".pos").split(".")[-1]
        for prefix, target in mapping.items():
            if leaf.startswith(prefix):
                suffix = leaf[len(prefix):].lstrip("_")
                result.append(by_name[f"{target}{int(suffix)}"])
                break
        else:
            result.append(by_name[leaf])
    return result


def _image(episode: int, frame: int, camera: str, duplicate_frame: int | None = None) -> np.ndarray:
    if duplicate_frame is not None and episode == 0 and frame == duplicate_frame:
        frame = 0
    x = np.arange(WIDTH, dtype=np.uint16)[None, :]
    y = np.arange(HEIGHT, dtype=np.uint16)[:, None]
    offset = CAMERAS.index(camera)
    array = np.empty((HEIGHT, WIDTH, 3), dtype=np.uint16)
    array[:, :, 0] = (x + 17 * episode + 3 * frame + 7 * offset) % 256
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
    stream.options = {"qp": "0"}
    for array in frames:
        frame = av.VideoFrame.from_ndarray(array, format="rgb24")
        for packet in stream.encode(frame):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()


def _write_legacy(
    root: Path,
    *,
    interleaved: bool,
    with_videos: bool,
    duplicate_frame: int | None = None,
    b3_pos: bool = False,
) -> Path:
    if b3_pos:
        state_names = B3_FIELDS
        action_names = B3_FIELDS
    else:
        state_names = INTERLEAVED_STATE if interleaved else GROUPED_STATE
        action_names = INTERLEAVED_ACTION if interleaved else GROUPED_ACTION
    root.mkdir(parents=True)
    (root / "meta" / "episodes").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)

    states, actions, timestamps = [], [], []
    frame_indexes, episode_indexes, indexes, task_indexes = [], [], [], []
    index = 0
    for episode in range(EPISODES):
        for frame in range(FRAMES):
            values = _values(episode, frame)
            states.append(_legacy_order(values, state_names))
            actions.append(_legacy_order(values, action_names))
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
                "task": pa.array(["dual arm manipulation"], type=pa.string()),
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
        "tasks": pa.array([["dual arm manipulation"]] * EPISODES, type=pa.list_(pa.string())),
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
            "shape": [len(state_names)],
            "names": state_names,
        },
        "action": {
            "dtype": "float32",
            "shape": [len(action_names)],
            "names": action_names,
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
                root / "videos" / f"observation.images.{camera}" / "chunk-000" / "file-000.mp4",
                frames,
            )
    return root


def _import(source: Path, out: Path, **kwargs):
    options = {
        "source": source,
        "out": out,
        "dataset_id": "own-real-jcr-mmr-002-test-000001",
        "created_at": "2026-01-01T00:00:00+08:00",
    }
    options.update(kwargs)
    return import_legacy_dualarm_v3(**options)


def test_profile_models_two_arms_and_two_normalized_grippers():
    profile = load_profile("jcr-mmr-002")
    assert profile.dof == 16
    assert profile.has_gripper is False
    assert profile.state_space().names == tuple(CANONICAL)
    assert profile.action_space().kind == "joint_position_absolute"
    assert [camera.key for camera in profile.cameras] == list(CAMERAS)
    grippers = [joint for joint in profile.joints if joint.name.endswith("_gripper")]
    assert [joint.unit for joint in grippers] == ["normalized", "normalized"]
    assert [joint.type for joint in grippers] == ["prismatic", "prismatic"]


@pytest.mark.parametrize("interleaved", [True, False])
def test_import_normalizes_both_layouts(tmp_path, interleaved):
    source = _write_legacy(tmp_path / "source", interleaved=interleaved, with_videos=False)
    root, digest = _import(source, tmp_path / "out")
    reader = NativeDatasetReader(root)
    assert reader.root_hash == digest
    manifest = reader.manifest
    assert manifest["robot"]["adapter_id"] == "jcr-mmr-002"
    assert manifest["state"]["names"] == CANONICAL
    assert manifest["action"]["names"] == CANONICAL
    assert manifest["state"]["truth"] == "commanded"
    assert manifest["state"]["truth_source"] == "command_cache"
    episodes = list(reader.episodes())
    assert len(episodes) == EPISODES
    expected = [BASE[name] + 0.0 for name in CANONICAL]
    assert episodes[0].frames[0]["observation"]["state"] == pytest.approx(expected)
    assert episodes[0].frames[0]["action"]["values"] == pytest.approx(expected)
    assert episodes[0].frames[1]["observation"]["state"] == pytest.approx(
        [BASE[name] + 0.01 for name in CANONICAL]
    )
    report = validate_dataset(root).to_dict()
    assert report["summary"]["result"] == "pass", [
        (check["id"], check["status"], check["message"])
        for check in report["checks"]
        if check["status"] != "pass"
    ]


def test_semantic_name_accepts_b3_pos_suffix():
    assert _semantic_name("left_arm_joint_1.pos") == "left_joint1"
    assert _semantic_name("action.left_arm_joint_1.pos") == "left_joint1"
    assert _semantic_name("right_gripper.pos") == "right_gripper"


def test_import_accepts_b3_pos_names(tmp_path):
    source = _write_legacy(
        tmp_path / "source", interleaved=False, with_videos=False, b3_pos=True
    )
    root, digest = _import(source, tmp_path / "out")
    reader = NativeDatasetReader(root)
    assert reader.root_hash == digest
    assert reader.manifest["state"]["names"] == CANONICAL
    assert reader.manifest["action"]["names"] == CANONICAL
    episodes = list(reader.episodes())
    expected = [BASE[name] for name in CANONICAL]
    assert episodes[0].frames[0]["observation"]["state"] == pytest.approx(expected)
    report = validate_dataset(root).to_dict()
    assert report["summary"]["result"] == "pass", [
        (check["id"], check["status"], check["message"])
        for check in report["checks"]
        if check["status"] != "pass"
    ]


def test_import_with_videos_and_episode_selection(tmp_path):
    source = _write_legacy(tmp_path / "source", interleaved=True, with_videos=True)
    root, _ = _import(source, tmp_path / "out", include_images=True, episodes="1")
    reader = NativeDatasetReader(root)
    episodes = list(reader.episodes())
    assert len(episodes) == 1
    assert episodes[0].image(0, "front").shape == (HEIGHT, WIDTH, 3)
    assert episodes[0].image(0, "wrist_right").shape == (HEIGHT, WIDTH, 3)
    report = validate_dataset(root).to_dict()
    assert report["summary"]["result"] == "pass", [
        (check["id"], check["status"], check["message"])
        for check in report["checks"]
        if check["status"] != "pass"
    ]


def test_legacy_duplicate_images_keep_rows(tmp_path):
    source = _write_legacy(
        tmp_path / "source", interleaved=False, with_videos=True, duplicate_frame=1
    )
    root, _ = _import(source, tmp_path / "out", include_images=True, dedup_images=True)
    reader = NativeDatasetReader(root)
    first = next(reader.episodes())
    assert len(first.frames) == FRAMES
    mapping = [json.loads(row) for row in (first.directory / "source_frames.jsonl").read_text().splitlines()]
    assert all(camera["duplicate"] for camera in mapping[1]["cameras"].values())
    assert [row["source_frame_index"] for row in mapping] == list(range(FRAMES))
    report = validate_dataset(root).to_dict()
    assert report["summary"]["result"] == "degraded"
    assert [c["id"] for c in report["checks"] if c["status"] == "fail"] == ["DQ-I08"]


def test_drop_startup_frames_removes_teleop_transient(tmp_path):
    source = _write_legacy(tmp_path / "source", interleaved=False, with_videos=False)
    table = pq.read_table(source / "data" / "chunk-000" / "file-000.parquet")
    actions = table.column("action").to_pylist()
    actions[0][13] = 1.7  # grouped right_joint7, within envelope but a startup jump
    table = table.set_column(1, "action", pa.array(actions, type=pa.list_(pa.float32())))
    pq.write_table(table, source / "data" / "chunk-000" / "file-000.parquet")

    root, _ = _import(source, tmp_path / "raw")
    assert validate_dataset(root).to_dict()["summary"]["result"] != "pass"

    root, _ = _import(
        source, tmp_path / "trimmed", dataset_id="own-real-jcr-mmr-002-test-000002",
        drop_startup_frames=1,
    )
    assert len(list(NativeDatasetReader(root).episodes())[0].frames) == FRAMES - 1
    report = validate_dataset(root).to_dict()
    assert report["summary"]["result"] == "pass", [
        (check["id"], check["status"], check["message"])
        for check in report["checks"]
        if check["status"] != "pass"
    ]


def test_unknown_joint_name_is_rejected(tmp_path):
    source = _write_legacy(tmp_path / "source", interleaved=False, with_videos=False)
    info_path = source / "meta" / "info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    info["features"]["observation.state"]["names"][0] = "robot_arm.mystery_joint"
    info_path.write_text(json.dumps(info), encoding="utf-8")
    with pytest.raises(DatasetError, match="cannot map legacy joint name"):
        _import(source, tmp_path / "out")


def test_out_of_envelope_action_is_rejected(tmp_path):
    source = _write_legacy(tmp_path / "source", interleaved=False, with_videos=False)
    table = pq.read_table(source / "data" / "chunk-000" / "file-000.parquet")
    actions = table.column("action").to_pylist()
    # Grouped layout: right_joint7 is index 13.
    actions[0][13] = 9.0
    table = table.set_column(1, "action", pa.array(actions, type=pa.list_(pa.float32())))
    pq.write_table(table, source / "data" / "chunk-000" / "file-000.parquet")
    with pytest.raises(DatasetError, match="outside profile envelope"):
        _import(source, tmp_path / "out")


def test_owner_teleop_envelope_extension_covers_a18_observed_commands():
    """A18 (owner_teleop_pipeline) commands exceed the A17 envelope on five joints."""
    profile = load_profile("jcr-mmr-002")
    joints = {joint.name: joint for joint in profile.joints}
    assert joints["left_joint6"].lower <= -1.4312
    assert joints["left_joint7"].upper >= 1.7139
    assert joints["right_joint2"].lower <= 0.4024
    assert joints["right_joint5"].upper >= 1.1641
    assert joints["right_joint6"].lower <= -1.1868


def test_owner_teleop_provenance_overrides_are_recorded(tmp_path):
    source = _write_legacy(tmp_path / "source", interleaved=False, with_videos=False)
    root, _ = _import(
        source,
        tmp_path / "out",
        dataset_id="jcr-mmr-002-20261003-dualarm-278",
        operator_session_id="owner-teleop-jcr-mmr-002-2026-09-11",
        authorization_ref="A18-owner-teleop-pipeline-2026-12-03",
        origin_catalog="phase0-audit/A18-owner-teleop-pipeline-2026-12-03/catalog.yaml",
        source_revision="a18-1003",
        calibration_source="A17+A18 joint envelope",
    )
    provenance = json.loads((root / "provenance.json").read_text(encoding="utf-8"))
    assert provenance["origin"]["catalog"] == (
        "phase0-audit/A18-owner-teleop-pipeline-2026-12-03/catalog.yaml"
    )
    assert provenance["capture"]["authorization_ref"] == "A18-owner-teleop-pipeline-2026-12-03"
    assert provenance["upstream"]["revision"] == "a18-1003"
    assert provenance["calibration"][0]["source"] == "A17+A18 joint envelope"


def test_normalized_gripper_full_scale_step_is_not_an_action_jump(tmp_path):
    """A 0..1 gripper closing by ~0.6 in one frame is normal actuation (A18)."""
    source = _write_legacy(tmp_path / "source", interleaved=False, with_videos=False)
    table = pq.read_table(source / "data" / "chunk-000" / "file-000.parquet")
    actions = table.column("action").to_pylist()
    # Grouped layout: left_gripper is index 14.
    actions[1][14] = 0.6
    table = table.set_column(1, "action", pa.array(actions, type=pa.list_(pa.float32())))
    pq.write_table(table, source / "data" / "chunk-000" / "file-000.parquet")
    root, _ = _import(source, tmp_path / "out")
    report = validate_dataset(root).to_dict()
    assert report["summary"]["result"] == "pass", [
        (check["id"], check["status"], check["message"])
        for check in report["checks"]
        if check["status"] != "pass"
    ]
