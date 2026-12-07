"""Loader compatibility smoke for the pinned 0.7.1 lerobot.

The base test environment does not install the optional `lerobot` extra, so this
module skips there. In the extra it proves the inference/policy surface that B3
`lerobot-jcr-mmr-002` uses is importable from the pinned upstream commit.
"""

import pytest

lerobot = pytest.importorskip("lerobot")


def test_pinned_lerobot_is_at_least_0_7_1():
    from importlib.metadata import version

    from packaging.version import Version

    assert Version(version("lerobot")) >= Version("0.7.1")


def test_pinned_lerobot_exposes_the_inference_contract():
    from lerobot.inference import (
        ActionChunk,
        ChunkRequest,
        ExecutionMode,
        FeatureSpec,
        ObservationSnapshot,
    )
    from lerobot.policies import QueueSnapshot

    for symbol in (
        ActionChunk,
        ChunkRequest,
        ExecutionMode,
        FeatureSpec,
        ObservationSnapshot,
        QueueSnapshot,
    ):
        assert symbol is not None
    assert FeatureSpec is not None
