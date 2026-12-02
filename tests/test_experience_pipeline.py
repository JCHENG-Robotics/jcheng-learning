"""Experience pipeline tests: audit, motion, corpus, registry, primitives."""

from __future__ import annotations

import json

import numpy as np
import pytest

from jcheng_learning.experience import (
    ExperimentRegistry,
    artifact_manifest,
    audit_dataset,
    build_regression_corpus,
    episode_features,
    flag_anomalies,
    motion_statistics,
    resample_for_stream,
    segment_episode,
)
from jcheng_learning.native.reader import NativeDatasetReader
from jcheng_learning.synthetic import generate


@pytest.fixture()
def dataset(tmp_path):
    root, _ = generate(root=tmp_path, profile_id="armpi_ultra", episodes=3, frames=30, fps=10)
    return root


def test_audit_dataset_counts_and_truth(dataset) -> None:
    audit = audit_dataset(dataset)
    assert audit["episodes"]["count"] == 3
    assert audit["episodes"]["frames"] == 90
    assert audit["state"]["truth"] == "measured"
    assert audit["source_class"] == "synthetic"
    assert audit["cameras"], "camera keys must come from the manifest"
    assert audit["limitations"]


def test_motion_statistics_and_segmentation(dataset) -> None:
    reader = NativeDatasetReader(dataset)
    episodes = list(reader.episodes())
    stats = motion_statistics(episodes)
    assert stats["frames"] == 90
    assert stats["dims"] == 6
    assert stats["velocity_abs"]["p95"] >= 0
    segments = [s for ep in episodes for s in segment_episode(ep, speed_threshold=0.01)]
    assert segments and all(s.frames >= 3 for s in segments)
    feats = [episode_features(ep) for ep in episodes]
    flags = flag_anomalies(feats)
    assert len(flags) == 3
    assert all("episode_id" in f and "score" in f for f in flags)


def test_regression_corpus_manifest(dataset, tmp_path) -> None:
    reader = NativeDatasetReader(dataset)
    out = tmp_path / "corpus.json"
    manifest = build_regression_corpus(reader, out, selection={reader.manifest["episodes"][0]["id"]: (0, 10)})
    assert out.is_file()
    assert manifest["episodes"][0]["frames"] == 10
    assert len(manifest["episodes"][0]["action_sha256"]) == 64
    assert manifest["truth"] == "measured"


def test_resample_for_stream_keeps_step_bound() -> None:
    action = np.zeros((40, 4))
    action[20:] = 0.2  # one 0.2 rad jump at 25 Hz
    out = resample_for_stream(action, source_hz=25, max_step_rad=0.08, max_hz=100)
    assert out["playback_hz"] <= 100
    assert out["output_max_step_rad"] <= 0.0800001
    assert out["time_scale"] >= 1.0
    assert out["limiting_rule"].startswith("per-step")


def test_registry_status_and_artifact_manifest(dataset, tmp_path) -> None:
    reg = ExperimentRegistry("test-run", tmp_path / "registry.json")
    reg.add("E01", "audit", phase=1, artifacts=["a.json"])
    reg.update("E01", status="COMPLETED", metrics={"frames": 90})
    reg.save()
    loaded = ExperimentRegistry.load(tmp_path / "registry.json")
    assert loaded.to_dict()["experiments"][0]["status"] == "COMPLETED"
    with pytest.raises(ValueError):
        reg.update("E01", status="DONE")
    manifest = artifact_manifest(tmp_path, exclude=("registry.json",))
    paths = {row["path"] for row in manifest}
    assert "registry.json" not in paths
    assert any(path.endswith(".json") for path in paths)


def test_candidate_primitives_optional(dataset) -> None:
    pytest.importorskip("sklearn")
    from jcheng_learning.experience import discover_candidates
    reader = NativeDatasetReader(dataset)
    episodes = list(reader.episodes())
    segments = [s for ep in episodes for s in segment_episode(ep, speed_threshold=0.01)]
    if len(segments) < 2:
        pytest.skip("not enough segments in the synthetic fixture")
    lib = discover_candidates(episodes, segments, k=2)
    assert lib["status"] == "candidate-only"
    assert lib["candidates"]
    assert all(c["status"] == "candidate" for c in lib["candidates"])
