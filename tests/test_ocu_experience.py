"""Tests for the OCU historical-experience inventory, splits and retrieval."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from jcheng_learning.experience.inventory import inventory_dataset
from jcheng_learning.experience.retrieval import (
    RetrievalError,
    bootstrap_episode_ci,
    evaluate,
    load_episode_arrays,
    paired_episode_delta,
)
from jcheng_learning.experience.splits import (
    build_manifest,
    build_groups,
    load_episode_manifest,
    write_manifest,
)

DIMS = 7


def _episode(root: Path, episode_id: str, *, offset: float, frames: int = 40, start_ns: int = 1_000_000_000) -> None:
    directory = root / "episodes" / episode_id
    directory.mkdir(parents=True)
    meta = {
        "schema": "jcheng.episode.v1",
        "episode_id": episode_id,
        "frames": frames,
        "start_ns": start_ns,
        "end_ns": start_ns + int(frames / 30 * 1e9),
        "nominal_fps": 30,
        "task": "test",
        "outcome": "unknown",
        "labels": [],
        "operator_session_id": "session-1",
    }
    (directory / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    lines = []
    for index in range(frames):
        phase = offset + index * 0.02
        state = [0.1 * (dim + 1) * np.sin(phase + dim) for dim in range(DIMS)]
        action = [value + 0.001 * (index % 5) for value in state]
        lines.append(
            json.dumps(
                {
                    "frame_index": index,
                    "t_ns": start_ns + index * 33_333_333,
                    "valid": True,
                    "observation": {"state": state, "truth": "measured", "images": {}},
                    "action": {"kind": "joint_position_absolute", "values": action},
                    "flags": [],
                }
            )
        )
    (directory / "frames.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _dataset(tmp_path: Path, count: int = 6) -> Path:
    root = tmp_path / "dataset"
    root.mkdir()
    episodes = []
    for index in range(count):
        episode_id = f"ep_{index:04d}"
        _episode(root, episode_id, offset=index * 0.5, start_ns=1_000_000_000 + index * 10_000_000_000)
        episodes.append({"id": episode_id, "frames": 40, "duration_s": 1.333, "task": "test", "outcome": "unknown"})
    manifest = {
        "schema": "jcheng.dataset.v1",
        "dataset_id": "synthetic-test",
        "created_at": "2026-12-06T00:00:00+00:00",
        "source_class": "synthetic",
        "robot": {"adapter_id": "piper_x", "adapter_version": "1.1.0", "dof": 6, "has_gripper": True},
        "state": {"truth": "measured", "truth_source": "bus_read"},
        "action": {"kind": "joint_position_absolute"},
        "cameras": {},
        "episodes": episodes,
    }
    (root / "dataset.yaml").write_text(yaml.safe_dump(manifest), encoding="utf-8")
    sums = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name != "SHA256SUMS":
            sums.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(root)}")
    (root / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    return root


def test_inventory_reads_the_manifest_without_images(tmp_path):
    root = _dataset(tmp_path)
    record = inventory_dataset(root)
    assert record.dataset_id == "synthetic-test"
    assert record.episodes == 6
    assert record.frames == 240
    assert record.root_sha256.startswith("sha256:")
    assert record.truth == "measured"
    assert record.outcomes == {"unknown": 6}


def test_episode_split_is_disjoint_and_hashed(tmp_path):
    root = _dataset(tmp_path)
    manifest = build_manifest(root, mode="episode", seed=7)
    splits = manifest["splits"]
    assert set(splits) == {"train", "validation", "test"}
    assert not set(splits["train"]) & set(splits["test"])
    assert not set(splits["validation"]) & set(splits["test"])
    assert sum(manifest["counts"].values()) == 6
    assert manifest["leakage_checks"]["episode_overlap"] == []
    assert manifest["leakage_checks"]["group_overlap"] == []
    assert manifest["manifest_hash"].startswith("sha256:")
    out = write_manifest(manifest, tmp_path / "split.json")
    assert json.loads(out.read_text())["manifest_hash"] == manifest["manifest_hash"]


def test_time_block_groups_are_contiguous(tmp_path):
    root = _dataset(tmp_path, count=12)
    groups = build_groups(load_episode_manifest(root), mode="time_block", block_size=4)
    assert groups == [
        [f"ep_{index:04d}" for index in range(4)],
        [f"ep_{index:04d}" for index in range(4, 8)],
        [f"ep_{index:04d}" for index in range(8, 12)],
    ]
    manifest = build_manifest(root, mode="time_block", seed=0, block_size=4)
    assert manifest["counts"]["test"] >= 1


def test_near_duplicate_groups_keep_copies_together(tmp_path):
    root = _dataset(tmp_path, count=5)
    # ep_0001 is a byte-for-byte copy of ep_0000's state trace.
    source = (root / "episodes" / "ep_0000" / "frames.jsonl").read_text(encoding="utf-8")
    (root / "episodes" / "ep_0001" / "frames.jsonl").write_text(source, encoding="utf-8")
    manifest = build_manifest(root, mode="near_duplicate", threshold=0.02)
    groups = {tuple(group["episodes"]) for group in manifest["groups"]}
    assert ("ep_0000", "ep_0001") in groups
    assert manifest["leakage_checks"]["cross_split_near_duplicates"] == []


def test_near_duplicate_mode_needs_a_root(tmp_path):
    root = _dataset(tmp_path)
    with pytest.raises(Exception):
        build_groups(load_episode_manifest(root), mode="near_duplicate")


def test_retrieval_index_predicts_and_is_deterministic(tmp_path):
    root = _dataset(tmp_path, count=6)
    train = ["ep_0000", "ep_0001", "ep_0002", "ep_0003"]
    test = ["ep_0004", "ep_0005"]
    first = evaluate(root, train_ids=train, test_ids=test, k=3, horizon=1, stride=1, query_stride=5)
    second = evaluate(root, train_ids=train, test_ids=test, k=3, horizon=1, stride=1, query_stride=5)
    assert first["aggregate"] == second["aggregate"]
    assert first["test_episodes"] == 2
    assert first["aggregate"]["retrieval_arm_mae_rad"] >= 0.0


def test_retrieval_rejects_too_few_frames(tmp_path):
    root = _dataset(tmp_path)
    path = root / "episodes" / "ep_0000" / "frames.jsonl"
    path.write_text(path.read_text(encoding="utf-8").splitlines()[0] + "\n", encoding="utf-8")
    with pytest.raises(RetrievalError):
        load_episode_arrays(root, "ep_0000")


def test_bootstrap_and_paired_delta_are_seeded():
    values = [0.1, 0.2, 0.3, 0.4, 0.5]
    first = bootstrap_episode_ci(values, seed=3, resamples=500)
    second = bootstrap_episode_ci(values, seed=3, resamples=500)
    assert first == second
    assert first["ci95_low"] <= first["mean"] <= first["ci95_high"]
    retrieval = {f"ep{index}": {"arm": values[index]} for index in range(5)}
    baseline = {f"ep{index}": {"arm": values[index] + 0.05} for index in range(5)}
    delta = paired_episode_delta(retrieval, baseline, field="arm", seed=0, resamples=500)
    assert delta["mean"] == pytest.approx(-0.05)
    assert delta["ci95_high"] < 0.0
