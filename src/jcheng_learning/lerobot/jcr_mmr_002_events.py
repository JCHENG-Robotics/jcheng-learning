"""Map sealed JCR-MMR-002 event frames to the ecosystem 16-D order.

B3 ``lerobot-jcr-mmr-002`` ``datasets/jcr-mmr-002/mapping.py`` projects sealed JCR-MMR-002 events:

- state: ``left_arm/right_arm.joints.position`` + ``*_gripper.opening``;
- action: ``command.left_arm/right_arm.joints.position`` + optional gripper
  commands.

This module ports only that pure 16-D projection. It does not read media,
write a dataset, or consume the JCR-MMR-002 event stream; those remain a separate
conversion job. Event values are B3 fields (``left_arm_joint_1.pos`` ...);
the returned vectors are the ecosystem ``jcr-mmr-002`` order
``L7, LG, R7, RG``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from ..jcr_mmr_002_order import B3_ACTION_FIELDS, B3_ARM_LEFT, B3_ARM_RIGHT, b3_to_ecosystem


def _event_dict(event: Any) -> Mapping[str, Any]:
    if not isinstance(event, Mapping):
        raise ValueError("JCR-MMR-002 event must be a mapping")
    return event


def _positions(
    container: Any,
    *,
    side: str,
    where: str,
    required: bool = True,
) -> list[float]:
    if not isinstance(container, Mapping):
        if required:
            raise ValueError(f"{where}: missing {side}_arm")
        return []
    joints = container.get("joints")
    positions = joints.get("position") if isinstance(joints, Mapping) else None
    if not isinstance(positions, (list, tuple)):
        raise ValueError(f"{where}: {side}_arm.joints.position must be a list")
    if required and len(positions) != 7:
        raise ValueError(f"{where}: {side}_arm needs 7 joint positions, got {len(positions)}")
    values = [float(value) for value in positions]
    if any(not math.isfinite(value) for value in values):
        raise ValueError(f"{where}: {side}_arm contains a non-finite value")
    return values


def _opening(section: Any, *, where: str) -> float:
    if section is None:
        return 0.0
    if not isinstance(section, Mapping):
        raise ValueError(f"{where}: gripper must be a mapping")
    value = float(section.get("opening", 0.0))
    if not math.isfinite(value):
        raise ValueError(f"{where}: gripper opening is not finite")
    return value


def state_values(event: Mapping[str, Any]) -> dict[str, float]:
    """Return the B3-field state values (arms + grippers)."""
    event = _event_dict(event)
    values: dict[str, float] = {}
    for side, fields in (("left", B3_ARM_LEFT), ("right", B3_ARM_RIGHT)):
        positions = _positions(event.get(f"{side}_arm"), side=side, where="robot_state")
        values.update(zip(fields, positions))
    for side in ("left", "right"):
        values[f"{side}_gripper.pos"] = _opening(
            event.get(f"{side}_gripper"), where=f"robot_state.{side}_gripper"
        )
    return values


def state_vector(event: Mapping[str, Any]) -> list[float]:
    """State in the ecosystem order L7, LG, R7, RG."""
    values = state_values(event)
    return b3_to_ecosystem([values[name] for name in B3_ACTION_FIELDS])


def action_values(
    event: Mapping[str, Any],
    *,
    fallback: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """Return B3-field action values from ``event["command"]``.

    ``fallback`` may carry the previous frame's B3-field values; gripper slots
    that the command does not carry are kept from it (or default to 0.0).
    """
    event = _event_dict(event)
    command = event.get("command")
    if not isinstance(command, Mapping):
        raise ValueError("JCR-MMR-002 event has no command")
    values = {str(key): float(value) for key, value in (fallback or {}).items()}
    for side, fields in (("left", B3_ARM_LEFT), ("right", B3_ARM_RIGHT)):
        positions = _positions(
            command.get(f"{side}_arm"), side=side, where="command"
        )
        values.update(zip(fields, positions))
    for side in ("left", "right"):
        key = f"{side}_gripper"
        if key in command:
            values[f"{side}_gripper.pos"] = _opening(
                command[key], where=f"command.{key}"
            )
        else:
            values.setdefault(f"{side}_gripper.pos", 0.0)
    return values


def action_vector(
    event: Mapping[str, Any],
    *,
    fallback: Mapping[str, float] | None = None,
) -> list[float]:
    """Action in the ecosystem order L7, LG, R7, RG."""
    values = action_values(event, fallback=fallback)
    return b3_to_ecosystem([values[name] for name in B3_ACTION_FIELDS])


def event_to_frame(
    event: Mapping[str, Any],
    *,
    fallback_action: Mapping[str, float] | None = None,
) -> tuple[list[float], list[float]]:
    """Return ``(state, action)`` vectors for one sealed event."""
    return state_vector(event), action_vector(event, fallback=fallback_action)


__all__ = [
    "action_values",
    "action_vector",
    "event_to_frame",
    "state_values",
    "state_vector",
]
