import math

import pytest

from jcheng_learning.inference.jcr_mmr_002_metrics import (
    JcrMmr002InferenceMetrics,
    JcrMmr002InferenceSample,
    _percentiles,
)


def sample(*, accepted=True, observation_age_s=0.1, media_skew_s=0.01, total_s=0.5):
    return JcrMmr002InferenceSample(
        observation_id=1,
        sequence_id=2,
        accepted=accepted,
        observation_age_s=observation_age_s,
        media_skew_s=media_skew_s,
        bridge_s=0.05,
        media_s=0.02,
        prediction_s=0.2,
        submit_s=0.03,
        total_s=total_s,
    )


def test_percentiles_are_nearest_rank():
    assert _percentiles([]) == {"p50": 0.0, "p95": 0.0, "p99": 0.0}
    values = [float(value) for value in range(1, 101)]
    result = _percentiles(values)
    assert result == {"p50": 51.0, "p95": 95.0, "p99": 99.0}
    assert _percentiles([4.2]) == {"p50": 4.2, "p95": 4.2, "p99": 4.2}


def test_summary_counts_rejections_and_refusals():
    metrics = JcrMmr002InferenceMetrics()
    metrics.record(sample(accepted=True))
    metrics.record(sample(accepted=False))
    metrics.record(sample(accepted=False))
    metrics.record_not_ready()
    metrics.record_not_ready()
    metrics.record_failure("lease")
    summary = metrics.summary()
    assert summary["count"] == 3
    assert summary["accepted"] == 1
    assert summary["rejected"] == 2
    assert summary["rejection_rate"] == pytest.approx(2 / 3)
    assert summary["not_ready_polls"] == 2
    assert summary["failures"] == {"lease": 1}
    assert summary["max_media_skew_s"] == pytest.approx(0.01)
    assert summary["max_observation_age_s"] == pytest.approx(0.1)
    assert summary["total_s"]["p50"] == pytest.approx(0.5)


def test_empty_summary_is_zeroed():
    summary = JcrMmr002InferenceMetrics().summary()
    assert summary["count"] == 0
    assert summary["rejection_rate"] == 0.0
    assert summary["total_s"]["p99"] == 0.0
    assert "max_media_skew_s" not in summary


def test_window_is_bounded_and_ordered():
    metrics = JcrMmr002InferenceMetrics(max_samples=9)
    for index in range(12):
        metrics.record(sample(total_s=float(index)))
    values = [item.total_s for item in metrics.snapshot()]
    assert values == [3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0]


def test_non_finite_sample_is_rejected():
    metrics = JcrMmr002InferenceMetrics()
    with pytest.raises(ValueError, match="must be finite"):
        metrics.record(sample(total_s=math.nan))
    assert metrics.snapshot() == []


def test_bad_max_samples_is_rejected():
    with pytest.raises(ValueError, match="max_samples must be positive"):
        JcrMmr002InferenceMetrics(max_samples=0)


def test_reset_clears_samples_and_counters():
    metrics = JcrMmr002InferenceMetrics()
    metrics.record(sample())
    metrics.record_not_ready()
    metrics.record_failure("media")
    metrics.reset()
    summary = metrics.summary()
    assert summary["count"] == 0
    assert summary["not_ready_polls"] == 0
    assert summary["failures"] == {}
