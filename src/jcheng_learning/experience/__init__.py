"""Reusable historical-experience analysis pipeline (ROS-free, offline).

This package composes the existing native reader and validator; it does not
duplicate import, validation or dataset writing. It never loads a policy,
publishes, opens a device or registers an executable skill.
"""

from .audit import audit_dataset
from .corpus import build_regression_corpus, resample_for_stream
from .motion import episode_features, flag_anomalies, motion_statistics, segment_episode
from .primitives import discover_candidates
from .registry import STATUSES, ExperimentRegistry, artifact_manifest

__all__ = [
    "STATUSES",
    "ExperimentRegistry",
    "artifact_manifest",
    "audit_dataset",
    "build_regression_corpus",
    "discover_candidates",
    "episode_features",
    "flag_anomalies",
    "motion_statistics",
    "resample_for_stream",
    "segment_episode",
]
