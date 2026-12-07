import pytest

from jcheng_learning.jcr_mmr_002_order import (
    B3_ACTION_FIELDS,
    B3_TO_ECOSYSTEM,
    ECOSYSTEM_ACTION_FIELDS,
    ECOSYSTEM_TO_B3,
    JCR_MMR_002_DIM,
    b3_action_names,
    b3_fields_to_ecosystem_names,
    b3_to_ecosystem,
    ecosystem_to_b3,
    validate_b3_action_names,
)


def test_constants_are_16d_and_named():
    assert len(B3_ACTION_FIELDS) == JCR_MMR_002_DIM
    assert len(ECOSYSTEM_ACTION_FIELDS) == JCR_MMR_002_DIM
    assert B3_ACTION_FIELDS[:7] == tuple(f"left_arm_joint_{i}.pos" for i in range(1, 8))
    assert B3_ACTION_FIELDS[7:14] == tuple(f"right_arm_joint_{i}.pos" for i in range(1, 8))
    assert B3_ACTION_FIELDS[14:] == ("left_gripper.pos", "right_gripper.pos")
    assert ECOSYSTEM_ACTION_FIELDS[7] == "left_gripper"
    assert ECOSYSTEM_ACTION_FIELDS[8] == "right_joint1"
    assert ECOSYSTEM_ACTION_FIELDS[15] == "right_gripper"


def test_permutation_matches_known_orders():
    assert B3_TO_ECOSYSTEM == (0, 1, 2, 3, 4, 5, 6, 14, 7, 8, 9, 10, 11, 12, 13, 15)
    assert ECOSYSTEM_TO_B3 == (0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 7, 15)
    assert b3_to_ecosystem(range(16)) == [0, 1, 2, 3, 4, 5, 6, 14, 7, 8, 9, 10, 11, 12, 13, 15]


def test_round_trip():
    values = [float(index) for index in range(16)]
    assert ecosystem_to_b3(b3_to_ecosystem(values)) == values
    assert b3_to_ecosystem(ecosystem_to_b3(values)) == values


def test_length_validation():
    with pytest.raises(ValueError, match="16-D"):
        b3_to_ecosystem([0.0] * 15)
    with pytest.raises(ValueError, match="16-D"):
        ecosystem_to_b3([0.0] * 17)


def test_checkpoint_name_mapping_and_validation():
    teleop = [f"teleop_arm.left_arm_joint_{i}" for i in range(1, 8)]
    teleop += [f"teleop_arm.right_arm_joint_{i}" for i in range(1, 8)]
    teleop += ["teleop_gripper.left_gripper", "teleop_gripper.right_gripper"]
    assert b3_action_names(teleop) == B3_ACTION_FIELDS
    assert validate_b3_action_names(teleop) == B3_ACTION_FIELDS
    with pytest.raises(ValueError, match="L7,R7,LG,RG"):
        validate_b3_action_names(teleop[:7] + teleop[14:] + teleop[7:14])


def test_field_names_to_ecosystem_order():
    assert b3_fields_to_ecosystem_names(B3_ACTION_FIELDS) == ECOSYSTEM_ACTION_FIELDS
    with pytest.raises(ValueError, match="exactly the B3"):
        b3_fields_to_ecosystem_names(B3_ACTION_FIELDS[:-1])
