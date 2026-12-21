"""OCU Closure L3 — offline replay tests.

Offline only. Synthetic fixtures are generated locally; no real data is
uploaded and no motion path is exercised.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from jcheng_learning.errors import DatasetError
from jcheng_learning.io.hashing import write_sha256sums
from jcheng_learning.io.jsonl import write_jsonl
from jcheng_learning.replay import load_recorded_commands, replay_observation
from jcheng_learning.synthetic import generate


@pytest.fixture()
def dataset(tmp_path: Path) -> Path:
    root, _ = generate(
        root=tmp_path / "ds",
        profile_id="armpi_ultra",
        episodes=1,
        frames=12,
        fps=10,
        seed=11,
        created_at="2026-01-01T00:00:00+08:00",
        image_size=(16, 12),
    )
    return root


def test_observation_replay_is_deterministic(dataset: Path) -> None:
    first = replay_observation(dataset).to_dict()
    second = replay_observation(dataset).to_dict()

    assert first["digest"] == second["digest"]
    assert first["mode"] == "OBSERVATION"
    assert first["motion_authority"] == "none"
    assert first["hardware_access"] is False
    assert first["replay_is_live_robot_experiment"] is False
    assert first["frame_count"] > 0
    assert first["monotonic"] is True
    assert first["truth_labels"] == ["measured"]


def test_independent_measurement_control_is_compared(dataset: Path) -> None:
    frames = [
        json.loads(line)
        for line in (dataset / "episodes" / "ep_0000" / "frames.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    write_jsonl(
        dataset / "episodes" / "ep_0000" / "measurements.jsonl",
        [
            {
                "t_ns": frame["t_ns"],
                "source": "GetBusServoState",
                "positions_rad": [value + 0.001 for value in frame["observation"]["state"]],
            }
            for frame in frames
        ],
    )
    write_sha256sums(dataset)
    report = replay_observation(dataset).to_dict()
    assert report["state_measurement_max_abs_diff"] == pytest.approx(0.001)


def test_recorded_commands_are_data_not_dispatch(dataset: Path) -> None:
    report = replay_observation(dataset)
    samples = load_recorded_commands(dataset)

    assert len(samples) == report.frame_count
    for sample in samples:
        assert len(sample.action) == len(report.joint_names)
        assert sample.frame_index >= 0


def test_tampered_dataset_fails_closed(dataset: Path) -> None:
    sums = dataset / "SHA256SUMS"
    sums.write_text("deadbeef  dataset.yaml\n", encoding="utf-8")
    with pytest.raises(DatasetError):
        replay_observation(dataset)


def test_real_dataset_if_available() -> None:
    root = os.environ.get("JCHENG_OCU_REAL_DATASET", "")
    if not root or not Path(root).is_dir():
        pytest.skip("set JCHENG_OCU_REAL_DATASET to replay the real dataset")
    report = replay_observation(root, "ep_0000").to_dict()
    assert report["source_class"] == "own-real"
    assert report["truth_labels"] == ["measured"]
    assert report["frame_count"] >= 1
    # Repeated replay must produce the same digest.
    assert report["digest"] == replay_observation(root, "ep_0000").to_dict()["digest"]


def test_replay_all_covers_every_episode(dataset: Path) -> None:
    from jcheng_learning.replay import replay_all

    reports = replay_all(dataset)
    assert reports
    assert len({report.episode_id for report in reports}) == len(reports)
    assert all(report.motion_authority == "none" for report in reports)
    assert all(report.monotonic for report in reports)
