"""Canonical kinematic-state contract: schema, round-trip and rejection."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest
from jsonschema import validate

from jcheng_learning.kinematics import (
    CanonicalJointState,
    ContractError,
    FrameTransform,
    JointLimitSet,
)
from jcheng_learning.lerobot.piper_semantics import canonicalize

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "kic" / "piper_x_state.json"
SCHEMA = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "jcheng_learning"
    / "schemas"
    / "kinematic-state.v1.schema.json"
)


def _payload() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def test_schema_and_round_trip():
    payload = _payload()
    validate(payload, json.loads(SCHEMA.read_text(encoding="utf-8")))
    state = CanonicalJointState.from_dict(payload)
    assert state.to_dict() == payload
    assert state.limit_report()["urdf_680fa925"]["within"][0] is True
    assert state.raw_from_canonical(state.canonical_from_raw((0.0,) * 7)) == pytest.approx((0.0,) * 7)


@pytest.mark.parametrize("raw", [(0.0,) * 7, (12.5, -100.0, 100.0, 4.0, -2.0, 9.0, 33.0)])
def test_recorder_mapping_matches_reference_and_is_invertible(raw):
    state = CanonicalJointState.from_dict(_payload())
    canonical = state.canonical_from_raw(raw)
    assert canonical == pytest.approx(canonicalize(raw), abs=1e-12)
    assert state.raw_from_canonical(canonical) == pytest.approx(raw)


def test_invalid_states_are_rejected():
    payload = _payload()
    bad = copy.deepcopy(payload)
    bad["joint_names"][1] = bad["joint_names"][0]
    with pytest.raises(ContractError, match="unique"):
        CanonicalJointState.from_dict(bad)

    bad = copy.deepcopy(payload)
    bad["units"][0] = "deg"
    with pytest.raises(ContractError, match="expected rad"):
        CanonicalJointState.from_dict(bad)

    bad = copy.deepcopy(payload)
    bad["limits"][0]["units"][0] = "m"
    with pytest.raises(ContractError, match="limit layer units"):
        CanonicalJointState.from_dict(bad)

    bad = copy.deepcopy(payload)
    bad["signs"][0] = 0
    with pytest.raises(ContractError, match="sign"):
        CanonicalJointState.from_dict(bad)

    bad = copy.deepcopy(payload)
    bad["positions"][0] = float("nan")
    with pytest.raises(ContractError, match="non-finite"):
        CanonicalJointState.from_dict(bad)

    bad = copy.deepcopy(payload)
    bad["calibration_id"] = ""
    with pytest.raises(ContractError, match="calibration"):
        CanonicalJointState.from_dict(bad)

    bad = copy.deepcopy(payload)
    bad["schema"] = "jcheng.kinematic.state.v0"
    with pytest.raises(ContractError, match="unsupported schema"):
        CanonicalJointState.from_dict(bad)


def test_limit_layers_are_not_forced_equal():
    state = CanonicalJointState.from_dict(_payload())
    report = state.limit_report()
    assert set(report) == {"urdf_680fa925", "recorder_firmware_envelope"}
    assert report["urdf_680fa925"]["status"] == "DOCUMENTED"
    assert report["recorder_firmware_envelope"]["status"] == "MEASURED"


def test_limit_set_rejects_bad_ranges():
    with pytest.raises(ContractError, match="lower exceeds upper"):
        JointLimitSet(
            name="bad",
            lower=(1.0,),
            upper=(0.0,),
            units=("rad",),
            source="test",
            revision="1",
            status="DOCUMENTED",
        )


def test_frame_transform_is_rigid():
    transform = FrameTransform(
        parent="link6",
        child="tcp",
        xyz=(0.0, 0.0, 0.15),
        rpy=(0.0, 0.0, 0.0),
        status="UNKNOWN",
    )
    matrix = transform.matrix()
    assert matrix[:3, :3] == pytest.approx(np.eye(3))
    assert matrix[:3, 3] == pytest.approx([0.0, 0.0, 0.15])
