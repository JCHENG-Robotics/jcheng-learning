"""Data types and settings for the ROS-free M3 inference core.

Nothing here imports ROS, DDS, torch or a device. The core is a pure function
of an observation, a robot profile, a model artifact and these settings; the
ROS 2 node and the model adapter are runtime-only wrappers added later.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, Sequence

INTENT_SCHEMA = "jcheng.learning.intent-proposal.v1"

# Stable refusal codes. A runtime log may carry the code; tests assert on it.
INVALID_CLOCK = "invalid_clock"
STALE_OBSERVATION = "stale_observation"
FUTURE_OBSERVATION = "future_observation"
INVALID_STATE = "invalid_state"
UNMEASURED_STATE = "unmeasured_state"
ARTIFACT_MISSING = "artifact_missing"
ARTIFACT_MISMATCH = "artifact_mismatch"
ARTIFACT_HASH_INVALID = "artifact_hash_invalid"
PROFILE_MISMATCH = "profile_mismatch"
PROFILE_INCOMPLETE = "profile_incomplete"
CHUNK_MISMATCH = "chunk_mismatch"
RATE_EXCEEDED = "rate_exceeded"
POLICY_ERROR = "policy_error"
INVALID_ACTION = "invalid_action"
STEP_TOO_LARGE = "step_too_large"
INVALID_INTENT = "invalid_intent"


@dataclass(frozen=True)
class Observation:
    """One observation delivered to the policy adapter.

    ``timestamp_ns`` and ``now_ns`` (passed to ``InferenceCore.propose``) must
    use the same clock. The runtime node is expected to convert ROS time to
    nanoseconds once and use a monotonic source for the deadman check.

    ``truth`` defaults to ``"unknown"`` so a caller that forgets to declare the
    source fails closed. The adapter must set it from the system state, never
    assume ``"measured"``.

    ``images`` is opaque to the core: the model adapter decodes and validates
    the camera payloads. The core only enforces state, truth and clock bounds.
    """

    timestamp_ns: int
    state: Sequence[float]
    truth: str = "unknown"
    source: str = "system"
    images: Mapping[str, Any] = field(default_factory=dict, compare=False)


@dataclass(frozen=True)
class InferenceSettings:
    """Bounds applied by the core before any intent is produced.

    The defaults are deliberately conservative and are not a motion
    authorization: enabling a runtime node still requires a contract change,
    a capability manifest with real scopes and rates, and a supervised session.
    """

    max_observation_age_ms: float = 250.0
    max_rate_hz: float = 1.0
    max_step_rad: float = 0.1
    max_gripper_step_m: float = 0.01
    expected_chunk_size: int = 50
    fps: float = 30.0
    require_measured_state: bool = True

    def __post_init__(self) -> None:
        for name in (
            "max_observation_age_ms",
            "max_rate_hz",
            "max_step_rad",
            "max_gripper_step_m",
            "fps",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a positive finite number")
        if int(self.expected_chunk_size) < 1:
            raise ValueError("expected_chunk_size must be positive")

    @property
    def step_interval_ns(self) -> int:
        return int(round(1_000_000_000 / float(self.fps)))

    @property
    def duration_s(self) -> float:
        return float(self.expected_chunk_size) / float(self.fps)

    @property
    def max_velocity_rad_s(self) -> float:
        return float(self.max_step_rad) * float(self.fps)


class PolicyLike(Protocol):
    """The minimal model adapter contract used by the core.

    The runtime adapter wraps SmolVLA and returns the absolute joint chunk
    (steps x dims, rad for joints and metres for the gripper). The core never
    loads the model itself.
    """

    action_dim: int
    chunk_size: int

    def predict_chunk(self, observation: Observation) -> Sequence[Sequence[float]]:
        ...


@dataclass(frozen=True)
class IntentProposal:
    """A bounded proposal, not a trajectory and not a command.

    ``positions`` are absolute joint positions in the profile's action space.
    ``raw_positions`` preserve the unclamped policy output for audit; they must
    not be published. ``clamped`` marks every value the core limited.
    """

    artifact_sha256: str
    profile_id: str
    profile_version: str
    joint_names: tuple[str, ...]
    units: tuple[str, ...]
    positions: tuple[tuple[float, ...], ...]
    raw_positions: tuple[tuple[float, ...], ...]
    clamped: tuple[tuple[bool, ...], ...]
    step_interval_ns: int
    max_velocity_rad_s: float
    duration_s: float
    observation_timestamp_ns: int
    created_at_ns: int
    schema: str = INTENT_SCHEMA
    source: str = "jcheng-learning"

    @property
    def steps(self) -> int:
        return len(self.positions)

    @property
    def action_dim(self) -> int:
        return len(self.joint_names)

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "source": self.source,
            "artifact_sha256": self.artifact_sha256,
            "profile": {"id": self.profile_id, "version": self.profile_version},
            "joint_names": list(self.joint_names),
            "units": list(self.units),
            "positions": [list(row) for row in self.positions],
            "raw_positions": [list(row) for row in self.raw_positions],
            "clamped": [list(row) for row in self.clamped],
            "step_interval_ns": self.step_interval_ns,
            "max_velocity_rad_s": self.max_velocity_rad_s,
            "duration_s": self.duration_s,
            "observation_timestamp_ns": self.observation_timestamp_ns,
            "created_at_ns": self.created_at_ns,
        }


__all__ = [
    "ARTIFACT_HASH_INVALID",
    "ARTIFACT_MISMATCH",
    "ARTIFACT_MISSING",
    "CHUNK_MISMATCH",
    "INTENT_SCHEMA",
    "INVALID_ACTION",
    "INVALID_CLOCK",
    "INVALID_INTENT",
    "INVALID_STATE",
    "FUTURE_OBSERVATION",
    "InferenceSettings",
    "IntentProposal",
    "Observation",
    "POLICY_ERROR",
    "PROFILE_INCOMPLETE",
    "PROFILE_MISMATCH",
    "PolicyLike",
    "RATE_EXCEEDED",
    "STALE_OBSERVATION",
    "STEP_TOO_LARGE",
    "UNMEASURED_STATE",
]
