"""Formal M2 config, split and dry-run checks (no GPU, no training)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from jcheng_learning.errors import DatasetError, UsageError
from jcheng_learning.formal import formal_plan, load_formal_config
from jcheng_learning.lerobot.export import _select_episodes
from jcheng_learning.native import NativeDatasetReader, NativeDatasetWriter
from jcheng_learning.profiles import load_profile
from jcheng_learning.provenance import software_block
from jcheng_learning.train import main as train_main

CREATED = "2026-01-01T00:00:00+00:00"
STATE = [0.0, 1.5, -1.4, 0.0, 0.0, 0.2, 0.0]


def _native_own_real(tmp_path: Path, *, episodes: int = 2) -> Path:
    profile = load_profile("piper_x")
    writer = NativeDatasetWriter(
        tmp_path / "native",
        "own-real-piper_x-test-000001",
        "own-real",
        profile,
        fps=5,
        created_at=CREATED,
        state_truth="measured",
        truth_source="bus_read",
        operator_session_id="test-session",
        capture={
            "method": "recording",
            "operator_session_id": "test-session",
            "authorization_ref": "test-authorization",
            "started_at": CREATED,
            "ended_at": CREATED,
        },
        calibration=[
            {
                "id": "test_joint1",
                "kind": "joint_range_m100_100",
                "joint": "joint1",
                "unit": "deg",
                "min": -150.0,
                "max": 150.0,
                "source": "test",
            }
        ],
        license_block={
            "dataset": "proprietary-owner",
            "consent": "owner-recorded",
            "redistribution": "none",
        },
        origin={"kind": "operator-recording", "public": False, "tool": "test"},
        software=software_block(),
        upstream={
            "repo_id": "local",
            "revision": "local",
            "files": [],
            "files_sha256": "sha256:" + "0" * 64,
        },
        transformations=[],
        include_images=False,
    )
    for episode in range(episodes):
        start = 1_000_000_000
        writer.begin_episode(f"ep_{episode:04d}", "test task", start_ns=start)
        for frame in range(4):
            writer.add_frame(
                t_ns=start + frame * 200_000_000,
                state=STATE,
                action=STATE,
                images={},
                truth="measured",
            )
        writer.end_episode()
    writer.finalize()
    return writer.root


def _config_payload(root: Path) -> dict:
    reader = NativeDatasetReader(root)
    return {
        "schema": "jcheng.m2.train-config.v1",
        "dataset": {
            "dataset_id": reader.dataset_id,
            "root_sha256": "sha256:" + reader.root_hash,
            "source_class": "own-real",
            "profile": "piper_x",
        },
        "split": {
            "train_episodes": ["ep_0000"],
            "validation_episodes": ["ep_0001"],
        },
        "training": {
            "policy": "lerobot/smolvla_base",
            "batch_size": 8,
            "grad_accum": 8,
            "optimizer_updates": 10,
            "seed": 0,
            "job_name": "test-formal",
        },
    }


def _write_config(tmp_path: Path, payload: dict) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def test_plan_uses_frozen_split(tmp_path):
    root = _native_own_real(tmp_path)
    config_path = _write_config(tmp_path, _config_payload(root))
    plan = formal_plan(
        config_path=config_path,
        dataset_root=root,
        work_dir=tmp_path / "work",
    )
    assert plan["dataset"]["dataset_id"] == "own-real-piper_x-test-000001"
    assert plan["dataset"]["verified"] is True
    assert plan["split"]["train_episodes"] == ["ep_0000"]
    assert plan["split"]["validation_episodes"] == ["ep_0001"]
    assert plan["split"]["train_frames"] == 4
    assert plan["training"]["micro_steps"] == 80
    assert plan["training"]["effective_batch_size"] == 64
    assert plan["exports"]["train"].endswith("lerobot-train")
    assert not (tmp_path / "work").exists()


def test_plan_rejects_overlap(tmp_path):
    root = _native_own_real(tmp_path)
    payload = _config_payload(root)
    payload["split"]["validation_episodes"] = ["ep_0000"]
    with pytest.raises(DatasetError, match="overlap"):
        formal_plan(
            config_path=_write_config(tmp_path, payload),
            dataset_root=root,
        )


def test_plan_rejects_unknown_episode(tmp_path):
    root = _native_own_real(tmp_path)
    payload = _config_payload(root)
    payload["split"]["train_episodes"] = ["ep_9999"]
    with pytest.raises(DatasetError, match="unknown episodes"):
        formal_plan(
            config_path=_write_config(tmp_path, payload),
            dataset_root=root,
        )


def test_plan_rejects_root_hash_mismatch(tmp_path):
    root = _native_own_real(tmp_path)
    payload = _config_payload(root)
    payload["dataset"]["root_sha256"] = "sha256:" + "0" * 64
    with pytest.raises(DatasetError, match="root hash"):
        formal_plan(
            config_path=_write_config(tmp_path, payload),
            dataset_root=root,
        )


def test_plan_rejects_command_cache_truth(tmp_path):
    root = _native_own_real(tmp_path)
    payload = _config_payload(root)
    manifest_path = root / "dataset.yaml"
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    manifest["state"]["truth_source"] = "command_cache"
    manifest_path.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    with pytest.raises(DatasetError, match="bus_read"):
        formal_plan(
            config_path=_write_config(tmp_path, payload),
            dataset_root=root,
            verify=False,
        )


def test_config_schema_rejects_missing_validation(tmp_path):
    root = _native_own_real(tmp_path)
    payload = _config_payload(root)
    del payload["split"]["validation_episodes"]
    with pytest.raises(UsageError, match="schema violation"):
        load_formal_config(_write_config(tmp_path, payload))


def test_cli_dry_run(tmp_path, capsys):
    root = _native_own_real(tmp_path)
    config_path = _write_config(tmp_path, _config_payload(root))
    code = train_main(
        [
            "formal",
            "--config",
            str(config_path),
            "--dataset-root",
            str(root),
            "--dry-run",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] is True
    assert payload["training"]["micro_steps"] == 80


def test_episode_selection_order_and_errors(tmp_path):
    root = _native_own_real(tmp_path)
    reader = NativeDatasetReader(root)
    available = list(reader.episodes())
    selected = _select_episodes(available, ["ep_0001"])
    assert [episode.episode_id for episode in selected] == ["ep_0001"]
    with pytest.raises(DatasetError, match="unknown episodes"):
        _select_episodes(available, ["ep_0000", "ep_9999"])
    with pytest.raises(DatasetError, match="duplicates"):
        _select_episodes(available, ["ep_0000", "ep_0000"])
    with pytest.raises(DatasetError, match="empty"):
        _select_episodes(available, [])
