import json

import pytest

from jcheng_learning.errors import InferenceRefused
from jcheng_learning.inference.models import INVALID_INTENT, IntentProposal
from jcheng_learning.inference.skill_intent import BODY_FIELDS, build_skill_intent

NAMES = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "gripper")
UNITS = ("rad", "rad", "rad", "rad", "rad", "rad", "m")
STEPS = 50


def _proposal(
    *,
    names=NAMES,
    units=UNITS,
    rows=None,
    steps=STEPS,
    step_interval_ns=33_333_333,
    max_velocity_rad_s=3.0,
    duration_s=50 / 30,
    timestamp_ns=1_234_567_890,
):
    if rows is None:
        rows = tuple(
            tuple(0.01 * dim + 0.001 * step for dim in range(len(names)))
            for step in range(steps)
        )
    clamped = tuple(tuple(False for _ in names) for _ in rows)
    return IntentProposal(
        artifact_sha256="sha256:" + "a" * 64,
        profile_id="piper_x",
        profile_version="1.0.0",
        joint_names=tuple(names),
        units=tuple(units),
        positions=tuple(tuple(row) for row in rows),
        raw_positions=tuple(tuple(row) for row in rows),
        clamped=clamped,
        step_interval_ns=step_interval_ns,
        max_velocity_rad_s=max_velocity_rad_s,
        duration_s=duration_s,
        observation_timestamp_ns=timestamp_ns,
        created_at_ns=timestamp_ns + 1,
    )


def _build(proposal=None, **overrides):
    arguments = {
        "intent_id": "intent-1",
        "seq": 7,
        "source": "jcheng-learning",
        "model_id": "m2-formal-piper-x-v1",
        "profile_hash": "sha256:" + "b" * 64,
        "gripper_name": "gripper",
    }
    arguments.update(overrides)
    return build_skill_intent(proposal or _proposal(), **arguments)


def test_body_fields_are_the_skill_intent_body():
    assert len(BODY_FIELDS) == 21
    payload = _build()
    assert set(payload) == BODY_FIELDS
    assert json.loads(json.dumps(payload))["steps"] == STEPS


def test_builds_the_flattened_chunk():
    payload = _build()
    assert payload["seq"] == 7
    assert payload["intent_id"] == "intent-1"
    assert payload["source"] == "jcheng-learning"
    assert payload["model_id"] == "m2-formal-piper-x-v1"
    assert payload["model_sha256"] == "sha256:" + "a" * 64
    assert payload["profile_id"] == "piper_x"
    assert payload["profile_version"] == "1.0.0"
    assert payload["profile_hash"] == "sha256:" + "b" * 64
    assert payload["joint_names"] == list(NAMES[:6])
    assert payload["steps"] == STEPS
    assert len(payload["positions"]) == STEPS * 6
    assert len(payload["gripper_positions"]) == STEPS
    assert payload["gripper_unit"] == "m"
    assert payload["step_interval_s"] == pytest.approx(33_333_333 / 1e9)
    assert payload["max_velocity_rad_s"] == pytest.approx(3.0)
    assert payload["duration_s"] == pytest.approx(50 / 30)
    assert payload["require_measured_state"] is True
    assert payload["chain_id"] == ""
    assert payload["observation_age_max_ms"] == 250


def test_observation_stamp_is_nanosecond_aligned():
    payload = _build()
    assert payload["observation_stamp"] == {"sec": 1, "nanosec": 234_567_890}


def test_idempotency_key_is_derived_from_the_proposal():
    payload = _build()
    assert payload["idempotency_key"] == (
        "jcheng-learning|sha256:" + "a" * 64 + "|1234567890"
    )


def test_arm_values_keep_the_profile_order():
    rows = tuple(
        tuple(float(10 * index + step) for index in range(7))
        for step in range(STEPS)
    )
    payload = _build(_proposal(rows=rows))
    assert payload["positions"][:6] == [0.0, 10.0, 20.0, 30.0, 40.0, 50.0]
    assert payload["gripper_positions"][0] == 60.0
    assert payload["positions"][6:12] == [1.0, 11.0, 21.0, 31.0, 41.0, 51.0]


def test_missing_gripper_is_refused():
    with pytest.raises(InferenceRefused) as caught:
        _build(gripper_name="wrist")
    assert caught.value.reason == INVALID_INTENT


def test_non_rad_arm_unit_is_refused():
    units = ("deg",) + UNITS[1:]
    with pytest.raises(InferenceRefused) as caught:
        _build(_proposal(units=units))
    assert caught.value.reason == INVALID_INTENT


def test_unsupported_gripper_unit_is_refused():
    units = UNITS[:6] + ("deg",)
    with pytest.raises(InferenceRefused) as caught:
        _build(_proposal(units=units))
    assert caught.value.reason == INVALID_INTENT


@pytest.mark.parametrize(
    "overrides",
    [
        {"intent_id": ""},
        {"source": " "},
        {"model_id": ""},
        {"profile_hash": ""},
        {"seq": -1},
        {"observation_age_max_ms": 0},
    ],
)
def test_invalid_identity_fields_are_refused(overrides):
    with pytest.raises(InferenceRefused) as caught:
        _build(**overrides)
    assert caught.value.reason == INVALID_INTENT


def test_empty_proposal_is_refused():
    with pytest.raises(InferenceRefused) as caught:
        _build(_proposal(rows=(), steps=0))
    assert caught.value.reason == INVALID_INTENT


def test_short_row_is_refused():
    rows = [(0.0,) * 6 for _ in range(STEPS)]
    with pytest.raises(InferenceRefused) as caught:
        _build(_proposal(rows=rows))
    assert caught.value.reason == INVALID_INTENT


def test_non_finite_value_is_refused():
    rows = [[0.0] * 7 for _ in range(STEPS)]
    rows[3][0] = float("nan")
    with pytest.raises(InferenceRefused) as caught:
        _build(_proposal(rows=rows))
    assert caught.value.reason == INVALID_INTENT


def test_non_positive_step_interval_is_refused():
    with pytest.raises(InferenceRefused) as caught:
        _build(_proposal(step_interval_ns=0))
    assert caught.value.reason == INVALID_INTENT
