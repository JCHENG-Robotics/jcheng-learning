"""Unit-consistent evaluator contract: synthetic numerical fixtures."""

from __future__ import annotations

import math

import numpy as np
import pytest

from jcheng_learning.errors import DatasetError, UsageError
from jcheng_learning.evaluate import (
    action_schema,
    frame_error_stats,
    parse_action_units,
)

NAMES = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "gripper")
UNITS = ("rad", "rad", "rad", "rad", "rad", "rad", "m")


def _fixture(steps=2, dims=7):
    truth = np.zeros((steps, dims), dtype=np.float32)
    prediction = np.zeros((steps, dims), dtype=np.float32)
    # joint1 error 0.1, joint2 0.2 ... joint6 0.6 on every step; gripper 0.01 m
    for dim in range(6):
        prediction[:, dim] = 0.1 * (dim + 1)
    prediction[:, 6] = 0.01
    return prediction, truth


def test_parse_units_requires_all_dimensions():
    assert parse_action_units("rad,rad,m") == ("rad", "rad", "m")
    with pytest.raises(UsageError):
        parse_action_units("")
    with pytest.raises(UsageError):
        parse_action_units("rad,,m")
    with pytest.raises(UsageError):
        parse_action_units("r4d,m")


def test_action_schema_requires_units_and_names_together():
    features = {"action": {"shape": [7], "names": list(NAMES)}}
    with pytest.raises(UsageError):
        action_schema(action_dim=7, features=features, units=UNITS, names=None)
    with pytest.raises(UsageError):
        action_schema(action_dim=7, features=features, units=None, names=NAMES)
    with pytest.raises(UsageError):
        action_schema(action_dim=7, features=features, units=UNITS[:6], names=NAMES)
    with pytest.raises(UsageError):
        action_schema(
            action_dim=7,
            features=features,
            units=UNITS,
            names=("gripper", "joint1", "joint2", "joint3", "joint4", "joint5", "joint6"),
        )
    assert action_schema(action_dim=7, features=features, units=UNITS, names=NAMES) == (
        NAMES,
        UNITS,
    )
    assert action_schema(action_dim=7, features={}, units=UNITS, names=NAMES) == (
        NAMES,
        UNITS,
    )


def test_legacy_output_is_unchanged_without_schema():
    prediction, truth = _fixture()
    stats = frame_error_stats(prediction, truth)
    legacy_keys = {
        "steps",
        "action_mae",
        "action_rmse",
        "action_mae_valid",
        "action_rmse_valid",
        "abs_sum",
        "abs_count",
        "valid_mask",
        "step_mae",
        "dim_mae",
    }
    assert legacy_keys <= set(stats)
    assert "unit_metrics" not in stats
    expected = float(np.abs(prediction).mean())
    assert stats["action_mae"] == pytest.approx(expected)


def test_joint_and_gripper_metrics_are_not_mixed():
    prediction, truth = _fixture()
    stats = frame_error_stats(
        prediction, truth, action_names=NAMES, action_units=UNITS
    )
    unit = stats["unit_metrics"]
    assert unit["rad"]["mae"] == pytest.approx(0.35)  # mean(0.1..0.6)
    assert unit["rad"]["rmse"] == pytest.approx(math.sqrt(np.mean([(0.1 * i) ** 2 for i in range(1, 7)])))
    assert unit["m"]["mae"] == pytest.approx(0.01)
    assert unit["m"]["rmse"] == pytest.approx(0.01)
    # Legacy aggregate is the 7-dimension mean, i.e. mixed units.
    assert stats["action_mae"] == pytest.approx((0.1 + 0.2 + 0.3 + 0.4 + 0.5 + 0.6 + 0.01) / 7)
    assert stats["action_mae"] != pytest.approx(unit["rad"]["mae"])
    assert len(stats["dim_rmse"]) == 7
    assert stats["dim_rmse"][0] == pytest.approx(0.1)


def test_rmse_uses_squared_errors_and_correct_denominator():
    truth = np.zeros((3, 1), dtype=np.float32)
    prediction = np.array([[1.0], [1.0], [-1.0]], dtype=np.float32)
    stats = frame_error_stats(prediction, truth)
    assert stats["steps"] == 3
    assert stats["action_mae"] == pytest.approx(1.0)
    assert stats["action_rmse"] == pytest.approx(1.0)
    with pytest.raises(DatasetError):
        frame_error_stats(
            prediction,
            truth,
            action_names=("a",),
            action_units=("rad", "m"),
        )


def test_padded_steps_are_excluded_from_valid_metrics():
    truth = np.zeros((2, 7), dtype=np.float32)
    prediction = np.zeros((2, 7), dtype=np.float32)
    prediction[0, 0] = 0.5
    prediction[1, 0] = 100.0
    stats = frame_error_stats(
        prediction,
        truth,
        pad=[False, True],
        action_names=NAMES,
        action_units=UNITS,
    )
    assert stats["unit_metrics"]["rad"]["mae"] > 1.0
    assert stats["unit_metrics"]["rad"]["mae_valid"] == pytest.approx(0.5 / 6)
    assert stats["valid_mask"] == [True, False]
