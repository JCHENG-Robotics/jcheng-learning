"""Bounded, dependency-free latency and freshness metrics for JcrMmr002 inference.

Ported from B3 ``lerobot-jcr_mmr_002`` ``robots/jcr_mmr_002/metrics.py``. The window is
in-memory and owned by an operator or benchmark process; these values are not
hardware qualification evidence without the checkpoint and deployment identity
that produced them. No torch/lerobot import and no device access.
"""

from __future__ import annotations

import math
import threading
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any

LATENCY_FIELDS = (
    "observation_age_s",
    "media_skew_s",
    "bridge_s",
    "media_s",
    "prediction_s",
    "submit_s",
    "total_s",
)


def _percentiles(values: list[float]) -> dict[str, float]:
    if not values:
        return {"p50": 0.0, "p95": 0.0, "p99": 0.0}
    ordered = sorted(values)
    last = len(ordered) - 1

    def pick(fraction: float) -> float:
        return ordered[min(last, max(0, round(fraction * last)))]

    return {"p50": pick(0.50), "p95": pick(0.95), "p99": pick(0.99)}


@dataclass(frozen=True)
class JcrMmr002InferenceSample:
    """One submitted inference attempt, accepted or rejected by JcrMmr002."""

    observation_id: int
    sequence_id: int
    accepted: bool
    observation_age_s: float
    media_skew_s: float
    bridge_s: float
    media_s: float
    prediction_s: float
    submit_s: float
    total_s: float


@dataclass
class JcrMmr002InferenceMetrics:
    """A bounded window of inference samples plus refusal counters."""

    max_samples: int = 1000
    samples: deque = field(init=False)
    not_ready_polls: int = 0
    failures: Counter = field(default_factory=Counter)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.max_samples <= 0:
            raise ValueError("max_samples must be positive")
        self.samples = deque(maxlen=self.max_samples)

    def record(self, sample: JcrMmr002InferenceSample) -> None:
        if not all(math.isfinite(getattr(sample, name)) for name in LATENCY_FIELDS):
            raise ValueError("inference metrics must be finite")
        with self._lock:
            self.samples.append(sample)

    def record_not_ready(self) -> None:
        with self._lock:
            self.not_ready_polls += 1

    def record_failure(self, stage: str) -> None:
        with self._lock:
            self.failures[str(stage)] += 1

    def snapshot(self) -> list[JcrMmr002InferenceSample]:
        with self._lock:
            return list(self.samples)

    def summary(self) -> dict[str, Any]:
        samples = self.snapshot()
        accepted = sum(1 for sample in samples if sample.accepted)
        rejected = len(samples) - accepted
        with self._lock:
            not_ready = self.not_ready_polls
            failures = dict(self.failures)
        summary: dict[str, Any] = {
            "count": len(samples),
            "accepted": accepted,
            "rejected": rejected,
            "rejection_rate": rejected / len(samples) if samples else 0.0,
            "not_ready_polls": not_ready,
            "failures": failures,
        }
        for name in LATENCY_FIELDS:
            summary[name] = _percentiles([getattr(sample, name) for sample in samples])
        if samples:
            summary["max_media_skew_s"] = max(sample.media_skew_s for sample in samples)
            summary["max_observation_age_s"] = max(
                sample.observation_age_s for sample in samples
            )
        return summary

    def reset(self) -> None:
        with self._lock:
            self.samples.clear()
            self.not_ready_polls = 0
            self.failures.clear()
