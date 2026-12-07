import pytest

from jcheng_learning.lerobot.jcr_mmr_002_events import (
    action_values,
    action_vector,
    event_to_frame,
    state_values,
    state_vector,
)


def arm(values):
    return {"joints": {"position": values}}


def robot_state(*, left=None, right=None, left_g=None, right_g=None):
    event = {
        "type": "robot_state",
        "left_arm": arm(left if left is not None else list(range(1, 8))),
        "right_arm": arm(right if right is not None else list(range(11, 18))),
    }
    if left_g is not None:
        event["left_gripper"] = {"opening": left_g}
    if right_g is not None:
        event["right_gripper"] = {"opening": right_g}
    return event


def command_event(*, left, right, left_g=None, right_g=None):
    command = {"left_arm": arm(left), "right_arm": arm(right)}
    if left_g is not None:
        command["left_gripper"] = {"opening": left_g}
    if right_g is not None:
        command["right_gripper"] = {"opening": right_g}
    return {"type": "robot_state", "command": command}


def test_state_values_use_b3_fields():
    values = state_values(robot_state(left_g=0.25, right_g=0.75))
    assert values["left_arm_joint_1.pos"] == 1.0
    assert values["right_arm_joint_7.pos"] == 17.0
    assert values["left_gripper.pos"] == 0.25
    assert values["right_gripper.pos"] == 0.75


def test_state_vector_is_ecosystem_order():
    vector = state_vector(robot_state(left_g=0.25, right_g=0.75))
    assert vector == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 0.25,
                      11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 0.75]


def test_action_vector_from_command():
    vector = action_vector(command_event(
        left=list(range(21, 28)), right=list(range(31, 38)),
        left_g=0.4, right_g=0.6,
    ))
    assert vector == [21.0, 22.0, 23.0, 24.0, 25.0, 26.0, 27.0, 0.4,
                      31.0, 32.0, 33.0, 34.0, 35.0, 36.0, 37.0, 0.6]


def test_action_grippers_fall_back_when_command_omits_them():
    fallback = {"left_gripper.pos": 0.3, "right_gripper.pos": 0.7}
    values = action_values(
        command_event(left=list(range(21, 28)), right=list(range(31, 38))),
        fallback=fallback,
    )
    assert values["left_gripper.pos"] == 0.3
    assert values["right_gripper.pos"] == 0.7
    assert values["left_arm_joint_1.pos"] == 21.0
    assert fallback == {"left_gripper.pos": 0.3, "right_gripper.pos": 0.7}


def test_action_grippers_default_to_zero_without_fallback():
    values = action_values(
        command_event(left=list(range(21, 28)), right=list(range(31, 38)))
    )
    assert values["left_gripper.pos"] == 0.0
    assert values["right_gripper.pos"] == 0.0


def test_state_requires_seven_joints():
    with pytest.raises(ValueError, match="7 joint positions"):
        state_vector(robot_state(left=list(range(1, 7))))


def test_command_is_required():
    with pytest.raises(ValueError, match="no command"):
        action_vector(robot_state())


def test_non_finite_is_rejected():
    with pytest.raises(ValueError, match="non-finite"):
        state_vector(robot_state(left=[float("nan")] + list(range(2, 8))))


def test_event_to_frame():
    state, action = event_to_frame(
        {**robot_state(left_g=0.1, right_g=0.9),
         "command": command_event(left=list(range(21, 28)),
                                  right=list(range(31, 38)),
                                  left_g=0.2, right_g=0.8)["command"]}
    )
    assert state[7] == 0.1 and state[15] == 0.9
    assert action[7] == 0.2 and action[15] == 0.8
