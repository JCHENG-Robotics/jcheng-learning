"""Pure JCR-MMR-002 policy I/O adapters: features, bridge state and action chunks.

Ported from B3 ``lerobot-jcr-mmr-002`` ``robots/jcr-mmr-002/policy_adapter.py`` without the
``lerobot.inference`` dependency. These adapters only map arrays and dicts:

- policy features in the ecosystem ``jcr-mmr-002`` order ``L7, LG, R7, RG``;
- the 16-D state from a bridge ``jcr-mmr-002.vla.observation`` payload;
- a canonical policy action chunk to the cross-layer action-chunk projection
  consumed by the bridge/Core.

They never start a policy, import torch/lerobot, talk to a device or admit an
action. Admission, timing and units stay with the bridge/Core.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..jcr_mmr_002_order import (
    B3_ACTION_FIELDS,
    ECOSYSTEM_ACTION_FIELDS,
    JCR_MMR_002_DIM,
    b3_to_ecosystem,
)

JcrMmr002_STATE_SEMANTICS = "jcr-mmr-002.joint_position_rad_gripper_normalized"
JcrMmr002_ACTION_SEMANTICS = "jcr-mmr-002.canonical_joint_target_rad_gripper_normalized"
ACTION_CHUNK_SCHEMA = "ercs.crosslayer.action_chunk.v1"


def _canonical_fields(fields: Sequence[str], label: str) -> tuple[str, ...]:
    names = tuple(fields)
    if names not in (B3_ACTION_FIELDS, ECOSYSTEM_ACTION_FIELDS):
        raise ValueError(
            f"JCR-MMR-002 {label} fields must be the B3 L7,R7,LG,RG or ecosystem "
            f"L7,LG,R7,RG order, got {names!r}"
        )
    return names


def _semantic_names(fields: Sequence[str]) -> dict[str, str]:
    """Map a canonical field name to the ecosystem bridge name."""
    mapped: dict[str, str] = {}
    for field in fields:
        if field.startswith("left_arm_joint_") and field.endswith(".pos"):
            name = "left_joint" + field[len("left_arm_joint_") : -len(".pos")]
        elif field.startswith("right_arm_joint_") and field.endswith(".pos"):
            name = "right_joint" + field[len("right_arm_joint_") : -len(".pos")]
        elif field == "left_gripper.pos":
            name = "left_gripper"
        elif field == "right_gripper.pos":
            name = "right_gripper"
        else:
            name = field
        mapped[field] = name
    return mapped


@dataclass(frozen=True)
class PolicyFeature:
    """One serving feature description, shaped like a lerobot ``FeatureSpec``."""

    name: str
    shape: tuple[int, ...]
    dtype: str
    kind: str
    names: tuple[str, ...] = ()
    semantics: str = ""


@dataclass(frozen=True)
class PolicyObservation:
    """One immutable policy observation built from an aligned JCR-MMR-002 frame."""

    features: Mapping[str, np.ndarray]
    capture_time: float
    task: str
    observation_id: str = ""


def policy_features(
    camera_streams: Sequence[str] = (),
    *,
    state_fields: Sequence[str] = ECOSYSTEM_ACTION_FIELDS,
    action_fields: Sequence[str] = ECOSYSTEM_ACTION_FIELDS,
    image_size: tuple[int, int] = (480, 640),
) -> tuple[tuple[PolicyFeature, ...], PolicyFeature]:
    """Return the ordered JCR-MMR-002 serving features and the action feature."""
    state = _canonical_fields(state_fields, "state")
    action = _canonical_fields(action_fields, "action")
    height, width = (int(value) for value in image_size)
    if height <= 0 or width <= 0:
        raise ValueError("image_size must be positive")
    if len(set(camera_streams)) != len(camera_streams):
        raise ValueError("camera roles must be unique")

    state_feature = PolicyFeature(
        name="observation.state",
        shape=(JCR_MMR_002_DIM,),
        dtype="float32",
        kind="tensor",
        names=state,
        semantics=JcrMmr002_STATE_SEMANTICS,
    )
    action_feature = PolicyFeature(
        name="action",
        shape=(JCR_MMR_002_DIM,),
        dtype="float32",
        kind="tensor",
        names=action,
        semantics=JcrMmr002_ACTION_SEMANTICS,
    )
    features = [state_feature]
    for role in camera_streams:
        if not isinstance(role, str) or not role:
            raise ValueError("camera role must be a non-empty string")
        features.append(
            PolicyFeature(
                name=f"observation.images.{role}",
                shape=(height, width, 3),
                dtype="uint8",
                kind="rgb",
                semantics="rgb_hwc_uint8",
            )
        )
    return tuple(features), action_feature


def bridge_state_vector(
    state: Mapping[str, Any],
    *,
    order: str = "ecosystem",
) -> np.ndarray:
    """Extract the 16-D state from a bridge ``jcr-mmr-002.vla.observation`` payload."""
    if order not in ("ecosystem", "b3"):
        raise ValueError(f"order must be 'ecosystem' or 'b3', got {order!r}")
    try:
        left = state["left_arm"]["position"]
        right = state["right_arm"]["position"]
        left_gripper = float(state["left_gripper"]["opening"])
        right_gripper = float(state["right_gripper"]["opening"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("JCR-MMR-002 state is missing arm/gripper positions") from exc
    if len(left) != 7 or len(right) != 7:
        raise ValueError("JCR-MMR-002 arm position must contain 7 joints")
    values = [*left, *right, left_gripper, right_gripper]
    if order == "ecosystem":
        values = b3_to_ecosystem(values)
    array = np.asarray(values, dtype=np.float32)
    if array.shape != (JCR_MMR_002_DIM,):
        raise ValueError(f"JCR-MMR-002 state must have {JCR_MMR_002_DIM} values, got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError("JCR-MMR-002 state contains non-finite values")
    return array


def observation_from_frame(
    state: np.ndarray,
    images: Mapping[str, np.ndarray],
    task: str,
    capture_time: float,
    *,
    state_fields: Sequence[str] = ECOSYSTEM_ACTION_FIELDS,
    observation_id: str = "",
) -> PolicyObservation:
    """Build one policy observation from an aligned JCR-MMR-002 frame."""
    _canonical_fields(state_fields, "state")
    state_array = np.asarray(state, dtype=np.float32).reshape(-1)
    if state_array.shape != (JCR_MMR_002_DIM,):
        raise ValueError(f"JCR-MMR-002 state must have {JCR_MMR_002_DIM} values, got {state_array.shape}")
    if not np.isfinite(state_array).all():
        raise ValueError("JCR-MMR-002 state contains non-finite values")
    if not isinstance(task, str):
        raise ValueError("task must be a string")
    capture = float(capture_time)
    if not np.isfinite(capture):
        raise ValueError("capture_time must be finite")

    features: dict[str, np.ndarray] = {"observation.state": state_array}
    for role, image in images.items():
        if not isinstance(role, str) or not role:
            raise ValueError("camera role must be a non-empty string")
        array = np.asarray(image)
        if array.ndim != 3 or array.shape[-1] != 3 or array.dtype != np.uint8:
            raise ValueError(
                f"JCR-MMR-002 image {role} must be HWC uint8, got {array.shape}/{array.dtype}"
            )
        features[f"observation.images.{role}"] = array
    return PolicyObservation(
        features=features,
        capture_time=capture,
        task=task,
        observation_id=observation_id,
    )


def action_chunk_from_canonical(
    canonical_actions: np.ndarray,
    *,
    action_fields: Sequence[str] = ECOSYSTEM_ACTION_FIELDS,
    action_interval_s: float,
    observation_id: int,
    sequence_id: int,
    session_id: int = 0,
    action_source_timestamp_ns: int = 0,
    deadline_ns: int = 0,
    client_id: int | None = None,
    lease_id: int | None = None,
    policy: Mapping[str, Any] | None = None,
    action_domain: str | None = None,
    units: Mapping[str, str] | None = None,
    continuous_refill: bool = False,
) -> dict[str, Any]:
    """Project a policy action chunk to the cross-layer action-chunk dict.

    ``dual_arm_joint_position`` is always left joints 1-7 then right joints
    1-7, independent of whether the input used the B3 or ecosystem field order.
    Gripper openings are clipped to ``[0, 1]``. Arm values are passed through.
    """
    fields = _canonical_fields(action_fields, "action")
    actions = np.asarray(canonical_actions, dtype=np.float32)
    if actions.ndim == 3:
        if actions.shape[0] != 1:
            raise ValueError("expected a single policy batch")
        actions = actions[0]
    if actions.ndim != 2 or actions.shape[1] != JCR_MMR_002_DIM:
        raise ValueError(f"expected (steps, {JCR_MMR_002_DIM}) actions, got {actions.shape}")
    if not np.isfinite(actions).all():
        raise ValueError("policy actions contain non-finite values")
    interval_s = float(action_interval_s)
    if interval_s <= 0:
        raise ValueError(f"action interval must be positive, got {interval_s}")

    semantic = _semantic_names(fields)
    arm_names = [f"left_joint{index}" for index in range(1, 8)]
    arm_names += [f"right_joint{index}" for index in range(1, 8)]
    knots: list[dict[str, Any]] = []
    for index, row in enumerate(actions):
        by_name = {
            semantic[field]: float(value)
            for field, value in zip(fields, row.tolist(), strict=True)
        }
        knot: dict[str, Any] = {
            "time_from_start_ms": int(round(index * interval_s * 1000.0)),
            "dual_arm_joint_position": [by_name[name] for name in arm_names],
            "left_gripper": {"opening": float(np.clip(by_name["left_gripper"], 0.0, 1.0))},
            "right_gripper": {"opening": float(np.clip(by_name["right_gripper"], 0.0, 1.0))},
        }
        knots.append(knot)

    chunk: dict[str, Any] = {
        "schema": ACTION_CHUNK_SCHEMA,
        "session_id": int(session_id),
        "sequence_id": int(sequence_id),
        "based_on_observation_id": int(observation_id),
        "action_source_timestamp_ns": int(action_source_timestamp_ns),
        "deadline_ns": int(deadline_ns),
        "continuous_refill": bool(continuous_refill),
        "knots": knots,
    }
    if client_id is not None:
        chunk["client_id"] = int(client_id)
    if lease_id is not None:
        chunk["lease_id"] = int(lease_id)
    if policy is not None:
        missing = [
            name
            for name in ("policy_id", "checkpoint", "processor_version")
            if not str(policy.get(name, "")).strip()
        ]
        if missing:
            raise ValueError(f"policy metadata is missing: {missing}")
        chunk["policy"] = {
            "policy_id": str(policy["policy_id"]),
            "checkpoint": str(policy["checkpoint"]),
            "processor_version": str(policy["processor_version"]),
            "action_domain_mask": int(policy.get("action_domain_mask", 0)),
        }
    if action_domain is not None:
        chunk["action_domain"] = str(action_domain)
    if units is not None:
        chunk["units"] = {str(key): str(value) for key, value in units.items()}
    return chunk
