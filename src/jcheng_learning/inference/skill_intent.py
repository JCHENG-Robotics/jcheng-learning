"""Bridge from the ROS-free proposal to the ``SkillIntent`` payload.

The ROS 2 wrapper adds the ``std_msgs/Header`` and the ``ContractVersion``;
this module produces the body in the field names of
``jcheng_interfaces/msg/SkillIntent.msg`` and enforces the shape the system
intake will check again. It imports no ROS, torch or interfaces package, so it
stays testable without the contract tag.

The core proposal holds all 7 action dimensions. The skill intent separates the
arm joints from the gripper, matching the profile: arm positions are row-major
``steps * len(joint_names)``, gripper positions are one value per step.
"""

from __future__ import annotations

import math
from typing import Any

from ..errors import InferenceRefused
from .models import INVALID_INTENT, IntentProposal

# Body fields produced here; the ROS wrapper adds ``header`` and ``contract``.
# Keep in sync with SkillIntent.msg (the node PR adds a real message test).
BODY_FIELDS = frozenset(
    {
        "seq",
        "intent_id",
        "idempotency_key",
        "source",
        "model_id",
        "model_sha256",
        "profile_id",
        "profile_version",
        "profile_hash",
        "observation_stamp",
        "observation_age_max_ms",
        "chain_id",
        "joint_names",
        "steps",
        "positions",
        "gripper_positions",
        "gripper_unit",
        "step_interval_s",
        "max_velocity_rad_s",
        "duration_s",
        "require_measured_state",
    }
)


def _time_parts(timestamp_ns: int) -> dict[str, int]:
    return {
        "sec": timestamp_ns // 1_000_000_000,
        "nanosec": timestamp_ns % 1_000_000_000,
    }


def _require_text(name: str, value: str) -> str:
    text = str(value).strip() if value is not None else ""
    if not text:
        raise InferenceRefused(INVALID_INTENT, f"{name} must not be empty")
    return text


def build_skill_intent(
    proposal: IntentProposal,
    *,
    intent_id: str,
    seq: int,
    source: str,
    model_id: str,
    profile_hash: str,
    gripper_name: str,
    observation_age_max_ms: int = 250,
    chain_id: str = "",
    require_measured_state: bool = True,
) -> dict[str, Any]:
    """Return the SkillIntent body for one bounded proposal.

    The caller owns ``intent_id`` and ``seq``; ``idempotency_key`` is derived
    from the source, artifact hash and observation stamp so a retry of the same
    proposal is recognisable. Values are validated here and again by the system
    intake; nothing is published by this function.
    """
    intent_id = _require_text("intent_id", intent_id)
    source = _require_text("source", source)
    model_id = _require_text("model_id", model_id)
    profile_hash = _require_text("profile_hash", profile_hash)
    seq = int(seq)
    if seq < 0:
        raise InferenceRefused(INVALID_INTENT, "seq must be >= 0")
    observation_age_max_ms = int(observation_age_max_ms)
    if observation_age_max_ms < 1:
        raise InferenceRefused(
            INVALID_INTENT, "observation_age_max_ms must be positive"
        )

    names = list(proposal.joint_names)
    units = list(proposal.units)
    if len(names) != len(units):
        raise InferenceRefused(
            INVALID_INTENT, "joint names and units have different lengths"
        )
    if gripper_name not in names:
        raise InferenceRefused(
            INVALID_INTENT, f"gripper {gripper_name!r} is not in the action space"
        )
    gripper_index = names.index(gripper_name)
    arm_indices = [index for index in range(len(names)) if index != gripper_index]
    if not arm_indices:
        raise InferenceRefused(INVALID_INTENT, "the arm has no joints")
    for index in arm_indices:
        if units[index] != "rad":
            raise InferenceRefused(
                INVALID_INTENT,
                f"arm joint {names[index]!r} unit is {units[index]!r}, not 'rad'",
            )
    gripper_unit = units[gripper_index]
    if gripper_unit not in ("m", "rad"):
        raise InferenceRefused(
            INVALID_INTENT, f"unsupported gripper unit {gripper_unit!r}"
        )

    steps = proposal.steps
    if steps < 1:
        raise InferenceRefused(INVALID_INTENT, "the proposal has no steps")
    positions: list[float] = []
    gripper_positions: list[float] = []
    for step, row in enumerate(proposal.positions):
        if len(row) != len(names):
            raise InferenceRefused(
                INVALID_INTENT,
                f"step {step} has {len(row)} values, expected {len(names)}",
            )
        for index in arm_indices:
            value = float(row[index])
            if not math.isfinite(value):
                raise InferenceRefused(
                    INVALID_INTENT, f"step {step} has a non-finite arm value"
                )
            positions.append(value)
        gripper_value = float(row[gripper_index])
        if not math.isfinite(gripper_value):
            raise InferenceRefused(
                INVALID_INTENT, f"step {step} has a non-finite gripper value"
            )
        gripper_positions.append(gripper_value)
    if len(positions) != steps * len(arm_indices):
        raise InferenceRefused(INVALID_INTENT, "flattened arm positions are short")
    if len(gripper_positions) != steps:
        raise InferenceRefused(INVALID_INTENT, "gripper positions are short")
    if proposal.step_interval_ns < 1:
        raise InferenceRefused(INVALID_INTENT, "step interval must be positive")
    if not math.isfinite(proposal.max_velocity_rad_s) or (
        proposal.max_velocity_rad_s <= 0
    ):
        raise InferenceRefused(INVALID_INTENT, "max velocity must be positive")
    if not math.isfinite(proposal.duration_s) or proposal.duration_s <= 0:
        raise InferenceRefused(INVALID_INTENT, "duration must be positive")

    return {
        "seq": seq,
        "intent_id": intent_id,
        "idempotency_key": (
            f"{source}|{proposal.artifact_sha256}|{proposal.observation_timestamp_ns}"
        ),
        "source": source,
        "model_id": model_id,
        "model_sha256": proposal.artifact_sha256,
        "profile_id": proposal.profile_id,
        "profile_version": proposal.profile_version,
        "profile_hash": profile_hash,
        "observation_stamp": _time_parts(proposal.observation_timestamp_ns),
        "observation_age_max_ms": observation_age_max_ms,
        "chain_id": str(chain_id),
        "joint_names": [names[index] for index in arm_indices],
        "steps": steps,
        "positions": positions,
        "gripper_positions": gripper_positions,
        "gripper_unit": gripper_unit,
        "step_interval_s": proposal.step_interval_ns / 1_000_000_000,
        "max_velocity_rad_s": float(proposal.max_velocity_rad_s),
        "duration_s": float(proposal.duration_s),
        "require_measured_state": bool(require_measured_state),
    }


__all__ = ["BODY_FIELDS", "build_skill_intent"]
