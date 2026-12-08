"""Cross-robot contract portability with mixed DOF and joint types."""

from __future__ import annotations

import json

from jcheng_learning.kinematics import JointLimitSet, from_positions


def test_mixed_revolute_prismatic_contract_round_trip():
    state = from_positions(
        [0.2, -0.3, 0.04],
        names=("shoulder", "elbow", "slider"),
        units=("rad", "rad", "m"),
        joint_types=("revolute", "revolute", "prismatic"),
        source="synthetic-second-robot",
        provenance={"class": "synthetic adapter", "physical_device": "no"},
        limits=(
            JointLimitSet(
                name="synthetic",
                lower=(-1.0, -2.0, 0.0),
                upper=(1.0, 2.0, 0.1),
                units=("rad", "rad", "m"),
                source="test fixture",
                revision="1",
                status="DOCUMENTED",
            ),
        ),
    )
    payload = state.to_dict()
    assert payload["units"] == ["rad", "rad", "m"]
    assert payload["joint_names"] == ["shoulder", "elbow", "slider"]
    assert json.loads(json.dumps(payload)) == payload
    assert state.limit_report()["synthetic"]["within"] == [True, True, True]
