"""Assemble a core Observation from a system state and camera frames.

This module imports no rclpy. The node converts ROS messages into plain
sequences and PIL images, then calls these helpers; the tests can exercise the
mapping without a ROS graph.
"""

from __future__ import annotations

import math
from typing import Sequence

from jcheng_learning.errors import InferenceRefused
from jcheng_learning.inference.models import INVALID_STATE, Observation
from jcheng_learning.profiles import Profile


def oldest_stamp_ns(stamps: Sequence[int]) -> int:
    """Return the oldest positive stamp in nanoseconds.

    A missing or zero stamp means the input was never stamped; refuse rather
    than fabricate an observation time.
    """
    values = [int(stamp) for stamp in stamps]
    if not values or any(value <= 0 for value in values):
        raise InferenceRefused(INVALID_STATE, "observation stamps must be positive")
    return min(values)


def state_vector(
    profile: Profile,
    joint_names: Sequence[str],
    positions: Sequence[float],
    gripper_position: float | None,
) -> tuple[float, ...]:
    """Build the profile state vector in the profile's name order.

    The system state may carry extra joints or a different order; the profile's
    state space is authoritative. Every profile joint must be present and the
    gripper comes from the separate ``gripper_position`` field.
    """
    names = [str(name) for name in joint_names]
    values = [float(value) for value in positions]
    if len(names) != len(values):
        raise InferenceRefused(
            INVALID_STATE, "joint_names and positions differ in length"
        )
    if len(set(names)) != len(names):
        raise InferenceRefused(INVALID_STATE, "duplicate joint names")
    by_name = dict(zip(names, values))

    space = profile.state_space()
    gripper_name = (
        profile.gripper.name if profile.has_gripper and profile.gripper else None
    )
    result: list[float] = []
    for name in space.names:
        if gripper_name is not None and name == gripper_name:
            if gripper_position is None:
                raise InferenceRefused(INVALID_STATE, "gripper position is missing")
            value = float(gripper_position)
        else:
            if name not in by_name:
                raise InferenceRefused(
                    INVALID_STATE, f"joint {name!r} is missing from the state"
                )
            value = by_name[name]
        if not math.isfinite(value):
            raise InferenceRefused(
                INVALID_STATE, f"state value {name!r} is non-finite"
            )
        result.append(value)
    return tuple(result)


def make_observation(
    *,
    state: tuple[float, ...],
    stamp_ns: int,
    truth: str,
    images: dict[str, object],
) -> Observation:
    """Wrap the assembled state and decoded frames as a core observation."""
    return Observation(
        timestamp_ns=int(stamp_ns),
        state=state,
        truth=str(truth),
        images=images,
        source="system",
    )


__all__ = ["make_observation", "oldest_stamp_ns", "state_vector"]
