"""KIC PiPER recorder semantics: units, mapping and read-only audit."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from jcheng_learning.lerobot.piper_semantics import (
    CALIBRATION_DEG,
    GRIPPER_STROKE_M,
    audit_dataset,
    canonicalize,
    dataset_fingerprint,
    get_profile,
    limit_report,
    normalized_m100_to_rad,
)

# First row of piper_20261129_085556_train, whose canonical conversion is
# recorded in own-real-piper_x-20261129-000004/episodes/ep_0000/frames.jsonl.
REFERENCE_RAW = [
    4.8373332,
    -100.0,
    100.0,
    5.69999981,
    -15.52923107,
    -17.41826057,
    0.30150753,
]
REFERENCE_CANONICAL = [
    0.12664108709588864,
    0.0,
    0.0,
    0.09948376403472542,
    -0.17617353812512757,
    -0.0878075087423013,
    0.0002999999949336052,
]
NAMES = [f"joint{index}.pos" for index in range(1, 7)] + ["gripper.pos"]


def test_normalized_mapping_reproduces_recorded_canonical_frame():
    mapped = canonicalize(np.asarray([REFERENCE_RAW]))[0]
    assert mapped == pytest.approx(REFERENCE_CANONICAL, abs=2e-8)
    assert mapped[3] > 0.0


def test_normalized_endpoints_cover_the_calibration_ranges():
    for index, name in enumerate(CALIBRATION_DEG):
        lower, upper = CALIBRATION_DEG[name]
        mapped = normalized_m100_to_rad(
            np.asarray([[-100.0 if i == index else 0.0 for i in range(6)]])
        )[0, index]
        assert mapped == pytest.approx(np.radians(lower))
        mapped = normalized_m100_to_rad(
            np.asarray([[100.0 if i == index else 0.0 for i in range(6)]])
        )[0, index]
        assert mapped == pytest.approx(np.radians(upper))


def test_inverted_gripper_is_dataset_specific():
    profile = "piper_m100_100_calibrated_inverted_gripper_v1"
    assert canonicalize(np.asarray([[0, 0, 0, 0, 0, 0, 0.2]]), profile)[0, 6] > 0.098
    assert canonicalize(np.asarray([[0, 0, 0, 0, 0, 0, 99.3]]), profile)[0, 6] < 0.001


def test_gripper_uses_the_documented_stroke():
    assert canonicalize(np.asarray([[0, 0, 0, 0, 0, 0, 0.0]]))[0, 6] == 0.0
    assert canonicalize(np.asarray([[0, 0, 0, 0, 0, 0, 100.0]]))[0, 6] == pytest.approx(
        GRIPPER_STROKE_M
    )


def test_mapping_domains_fail_closed():
    with pytest.raises(ValueError, match="RANGE_M100_100"):
        canonicalize(np.asarray([[101.0, 0, 0, 0, 0, 0, 50.0]]))
    with pytest.raises(ValueError, match="0..100"):
        canonicalize(np.asarray([[0, 0, 0, 0, 0, 0, 100.6]]), "piper_m100_100_calibrated_v1")
    with pytest.raises(ValueError, match="unknown PiPER mapping"):
        get_profile("not-a-mapping")


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), float("-inf")])
def test_mapping_rejects_non_finite_recorder_values(invalid):
    raw = np.asarray(REFERENCE_RAW, dtype=np.float64)
    raw[6] = invalid
    with pytest.raises(ValueError, match="must be finite"):
        canonicalize(raw)


def test_degrees_hypothesis_is_rejected_by_model_limits():
    degrees = canonicalize(np.asarray([[-100.0] + [100.0] * 5 + [50.0]]), "raw_degrees_hypothesis")
    report = limit_report(degrees)
    # J3 cannot be +100 deg in the vendor model; J4/J5 also exceed the
    # narrower URDF envelope while remaining inside the firmware envelope.
    assert report["joint3"]["urdf_violations"] == 1
    assert report["joint4"]["urdf_violations"] == 1
    assert report["joint5"]["urdf_violations"] == 1


def _write_minimal_dataset(root: Path) -> Path:
    (root / "data" / "chunk-000").mkdir(parents=True)
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    states = []
    actions = []
    timestamps = []
    frames = []
    episodes = []
    indexes = []
    episode_indexes = []
    index = 0
    for episode in range(2):
        for frame in range(2):
            row = [
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                50.0,
            ]
            row[0] = float(episode * 10 + frame)
            states.append(row)
            actions.append(row)
            timestamps.append(round(frame / 5.0, 6))
            frames.append(frame)
            episode_indexes.append(episode)
            indexes.append(index)
            index += 1
        episodes.append(
            {
                "episode_index": episode,
                "length": 2,
                "dataset_from_index": episode * 2,
                "dataset_to_index": (episode + 1) * 2,
                "tasks": ["test"],
                "videos/observation.images.top/chunk_index": 0,
                "videos/observation.images.top/file_index": 0,
                "videos/observation.images.top/from_timestamp": 0.0,
                "videos/observation.images.top/to_timestamp": 0.4,
            }
        )
    pq.write_table(
        pa.table(
            {
                "observation.state": pa.array(states, type=pa.list_(pa.float32())),
                "action": pa.array(actions, type=pa.list_(pa.float32())),
                "timestamp": pa.array(timestamps, type=pa.float32()),
                "frame_index": pa.array(frames, type=pa.int64()),
                "episode_index": pa.array(episode_indexes, type=pa.int64()),
                "index": pa.array(indexes, type=pa.int64()),
                "task_index": pa.array([0] * len(states), type=pa.int64()),
            }
        ),
        root / "data" / "chunk-000" / "file-000.parquet",
    )
    pq.write_table(pa.Table.from_pylist(episodes), root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    pq.write_table(
        pa.table({"task_index": pa.array([0], type=pa.int64()), "task": pa.array(["test"])}),
        root / "meta" / "tasks.parquet",
    )
    (root / "meta" / "info.json").write_text(
        json.dumps(
            {
                "codebase_version": "v3.0",
                "fps": 5,
                "features": {
                    "observation.state": {"dtype": "float32", "shape": [7], "names": NAMES},
                    "action": {"dtype": "float32", "shape": [7], "names": NAMES},
                    "observation.images.top": {"dtype": "video", "shape": [480, 640, 3]},
                },
                "total_episodes": 2,
                "total_frames": 4,
                "total_tasks": 1,
                "robot_type": "piper_follower_fb",
            }
        ),
        encoding="utf-8",
    )
    return root


def test_audit_is_read_only_and_handles_per_episode_timestamps(tmp_path):
    root = _write_minimal_dataset(tmp_path / "dataset")
    before = dataset_fingerprint(root)
    result = audit_dataset(
        root,
        mapping_ids=("piper_m100_100_calibrated_v1", "raw_degrees_hypothesis"),
        applicability="INFERRED",
    )
    after = dataset_fingerprint(root)
    assert before["fingerprint"] == after["fingerprint"]
    assert result["read_only"] is True
    assert len(result["episodes"]) == 2
    assert all(not episode["non_monotonic"] for episode in result["episodes"])
    assert result["mapping_applicability"] == "INFERRED"
    evaluated = result["mapping_candidates"]["piper_m100_100_calibrated_v1"]
    assert evaluated["status"] == "EVALUATED"
    assert evaluated["state_limits"]["joint2"]["urdf_violations"] == 0
