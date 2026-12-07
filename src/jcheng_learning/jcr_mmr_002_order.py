"""JCR-MMR-002 16-D action order adapter (B3 canonical <-> ecosystem profile).

Two valid JCR-MMR-002 orders exist and must never be mixed by column index:

- **B3 / lerobot-jcr-mmr-002** (``JCR_MMR_002_ACTION_FIELDS``): left 7 arm joints, right 7 arm
  joints, left gripper, right gripper — ``L7, R7, LG, RG``.
- **Ecosystem** ``jcr-mmr-002`` / ``jcr-mmr-002``: left 7 arm joints, left
  gripper, right 7 arm joints, right gripper — ``L7, LG, R7, RG``.

The legacy JCR-MMR-002 importer normalises by semantic name; this module is the pure
permutation for checkpoint and dataset boundaries. It has no lerobot/torch
dependency so it can be used by base tooling and tests.
"""

from __future__ import annotations

from typing import Sequence

JCR_MMR_002_DIM = 16

B3_ARM_LEFT = tuple(f"left_arm_joint_{index}.pos" for index in range(1, 8))
B3_ARM_RIGHT = tuple(f"right_arm_joint_{index}.pos" for index in range(1, 8))
B3_GRIPPER_FIELDS = ("left_gripper.pos", "right_gripper.pos")
B3_ACTION_FIELDS = B3_ARM_LEFT + B3_ARM_RIGHT + B3_GRIPPER_FIELDS

ECOSYSTEM_ACTION_FIELDS = (
    tuple(f"left_joint{index}" for index in range(1, 8))
    + ("left_gripper",)
    + tuple(f"right_joint{index}" for index in range(1, 8))
    + ("right_gripper",)
)

# indexes[ecosystem_index] = b3_index
B3_TO_ECOSYSTEM = (0, 1, 2, 3, 4, 5, 6, 14, 7, 8, 9, 10, 11, 12, 13, 15)
# indexes[b3_index] = ecosystem_index
ECOSYSTEM_TO_B3 = (0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 7, 15)


def _reorder(values: Sequence, indexes: Sequence[int], label: str) -> list:
    if len(values) != JCR_MMR_002_DIM:
        raise ValueError(f"{label} must be {JCR_MMR_002_DIM}-D, got {len(values)}")
    return [values[index] for index in indexes]


def b3_to_ecosystem(values: Sequence) -> list:
    """Permute a B3-order 16-D state/action vector to the ecosystem order."""
    return _reorder(values, B3_TO_ECOSYSTEM, "B3 vector")


def ecosystem_to_b3(values: Sequence) -> list:
    """Permute an ecosystem-order 16-D state/action vector to B3 order."""
    return _reorder(values, ECOSYSTEM_TO_B3, "ecosystem vector")


def b3_action_names(names: Sequence[str]) -> tuple[str, ...]:
    """Map checkpoint action names to B3 field names, preserving order.

    Supports ``teleop_arm.<joint>``, ``teleop_gripper.<gripper>`` and already
    canonical ``<field>.pos`` names.
    """
    mapped: list[str] = []
    for raw in names:
        name = str(raw)
        if name.startswith("teleop_arm."):
            mapped.append(name[len("teleop_arm.") :] + ".pos")
        elif name.startswith("teleop_gripper."):
            mapped.append(name[len("teleop_gripper.") :] + ".pos")
        elif name.endswith(".pos"):
            mapped.append(name)
        else:
            raise ValueError(f"unsupported checkpoint action name: {name}")
    return tuple(mapped)


def validate_b3_action_names(names: Sequence[str]) -> tuple[str, ...]:
    """Return the mapped names, or raise if they are not the B3 order."""
    mapped = b3_action_names(names)
    if mapped != B3_ACTION_FIELDS:
        raise ValueError(
            "checkpoint action order does not match B3 L7,R7,LG,RG: "
            f"{mapped!r} != {B3_ACTION_FIELDS!r}"
        )
    return mapped


def _b3_field_to_ecosystem(field: str) -> str:
    if field.startswith("left_arm_joint_") and field.endswith(".pos"):
        return "left_joint" + field[len("left_arm_joint_") : -len(".pos")]
    if field.startswith("right_arm_joint_") and field.endswith(".pos"):
        return "right_joint" + field[len("right_arm_joint_") : -len(".pos")]
    if field == "left_gripper.pos":
        return "left_gripper"
    if field == "right_gripper.pos":
        return "right_gripper"
    raise ValueError(f"unsupported B3 field name: {field}")


def b3_fields_to_ecosystem_names(names: Sequence[str]) -> tuple[str, ...]:
    """Map B3-order field names to ecosystem-order field names.

    The value vector must use :func:`b3_to_ecosystem` with the same order.
    """
    if tuple(str(name) for name in names) != B3_ACTION_FIELDS:
        raise ValueError("names must be exactly the B3 L7,R7,LG,RG action fields")
    mapped = [_b3_field_to_ecosystem(str(name)) for name in names]
    return tuple(mapped[index] for index in B3_TO_ECOSYSTEM)


__all__ = [
    "B3_ACTION_FIELDS",
    "B3_ARM_LEFT",
    "B3_ARM_RIGHT",
    "B3_GRIPPER_FIELDS",
    "B3_TO_ECOSYSTEM",
    "ECOSYSTEM_ACTION_FIELDS",
    "ECOSYSTEM_TO_B3",
    "JCR_MMR_002_DIM",
    "b3_action_names",
    "b3_fields_to_ecosystem_names",
    "b3_to_ecosystem",
    "ecosystem_to_b3",
    "validate_b3_action_names",
]
