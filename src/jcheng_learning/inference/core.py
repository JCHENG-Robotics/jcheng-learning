"""ROS-free, fail-closed inference core for M3.

The core turns one observation into a bounded intent proposal. It does not
publish, subscribe, hold a lease, load a model or touch a device; the runtime
node supplies a model adapter and a verified artifact, and the system layer
remains the only origin of motion.

Every refusal is an ``InferenceRefused`` with a stable reason code so the
runtime can log and test the failure instead of parsing messages.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..errors import InferenceRefused
from ..profiles.registry import Profile
from .artifact import ModelArtifact
from .models import (
    CHUNK_MISMATCH,
    FUTURE_OBSERVATION,
    INVALID_ACTION,
    INVALID_CLOCK,
    INVALID_STATE,
    POLICY_ERROR,
    PROFILE_INCOMPLETE,
    PROFILE_MISMATCH,
    RATE_EXCEEDED,
    STALE_OBSERVATION,
    STEP_TOO_LARGE,
    UNMEASURED_STATE,
    InferenceSettings,
    IntentProposal,
    Observation,
    PolicyLike,
)


@dataclass(frozen=True)
class _ActionLimits:
    names: tuple[str, ...]
    units: tuple[str, ...]
    lower: tuple[float, ...]
    upper: tuple[float, ...]
    gripper_index: int | None


def _action_limits(profile: Profile) -> _ActionLimits:
    state = profile.state_space()
    action = profile.action_space()
    if state.names != action.names or state.units != action.units:
        raise InferenceRefused(
            PROFILE_MISMATCH,
            "state and action spaces must share names and units",
        )
    expected = len(profile.joints) + (1 if profile.has_gripper else 0)
    if len(action.names) != expected:
        raise InferenceRefused(
            PROFILE_MISMATCH,
            f"action space has {len(action.names)} dims, profile expects {expected}",
        )
    if not action.limits_known:
        raise InferenceRefused(
            PROFILE_INCOMPLETE, "action-space limits are not known"
        )

    joints = sorted(profile.joints, key=lambda joint: joint.index)
    lower: list[float] = []
    upper: list[float] = []
    for joint in joints:
        if joint.lower is None or joint.upper is None:
            raise InferenceRefused(
                PROFILE_INCOMPLETE, f"joint {joint.name} has no position limits"
            )
        lo = float(joint.lower)
        hi = float(joint.upper)
        if not math.isfinite(lo) or not math.isfinite(hi) or lo > hi:
            raise InferenceRefused(
                PROFILE_INCOMPLETE, f"joint {joint.name} has invalid limits"
            )
        if action.units[joint.index] != joint.unit:
            raise InferenceRefused(
                PROFILE_MISMATCH,
                f"joint {joint.name} unit {joint.unit!r} != action unit "
                f"{action.units[joint.index]!r}",
            )
        lower.append(lo)
        upper.append(hi)

    gripper_index: int | None = None
    if profile.has_gripper:
        gripper = profile.gripper
        if gripper is None:
            raise InferenceRefused(
                PROFILE_INCOMPLETE, "profile has a gripper flag but no gripper block"
            )
        if gripper.closed is None or gripper.open is None:
            raise InferenceRefused(
                PROFILE_INCOMPLETE, "gripper closed/open positions are not known"
            )
        closed = float(gripper.closed)
        opened = float(gripper.open)
        if not math.isfinite(closed) or not math.isfinite(opened):
            raise InferenceRefused(
                PROFILE_INCOMPLETE, "gripper closed/open positions are invalid"
            )
        if gripper.index != len(joints):
            raise InferenceRefused(
                PROFILE_MISMATCH,
                f"gripper index {gripper.index} != {len(joints)}",
            )
        if action.units[gripper.index] != gripper.unit:
            raise InferenceRefused(
                PROFILE_MISMATCH,
                f"gripper unit {gripper.unit!r} != action unit "
                f"{action.units[gripper.index]!r}",
            )
        lower.append(min(closed, opened))
        upper.append(max(closed, opened))
        gripper_index = gripper.index

    return _ActionLimits(
        names=tuple(action.names),
        units=tuple(action.units),
        lower=tuple(lower),
        upper=tuple(upper),
        gripper_index=gripper_index,
    )


class InferenceCore:
    """Produce a bounded intent proposal or refuse; never both."""

    def __init__(
        self,
        *,
        profile: Profile,
        artifact: ModelArtifact,
        policy: PolicyLike,
        settings: InferenceSettings | None = None,
    ) -> None:
        self.profile = profile
        self.artifact = artifact
        self.policy = policy
        self.settings = settings or InferenceSettings()
        self._limits = _action_limits(profile)
        action_dim = int(getattr(policy, "action_dim", -1))
        if action_dim != len(self._limits.names):
            raise InferenceRefused(
                PROFILE_MISMATCH,
                f"policy action_dim {action_dim} != profile "
                f"{len(self._limits.names)}",
            )
        chunk_size = int(getattr(policy, "chunk_size", -1))
        if chunk_size != int(self.settings.expected_chunk_size):
            raise InferenceRefused(
                CHUNK_MISMATCH,
                f"policy chunk_size {chunk_size} != "
                f"{self.settings.expected_chunk_size}",
            )
        self._last_ns: int | None = None

    def propose(
        self, observation: Observation, *, now_ns: int
    ) -> IntentProposal:
        now, timestamp = self._clock(observation, now_ns)
        age_ns = now - timestamp
        max_age_ns = int(round(self.settings.max_observation_age_ms * 1_000_000))
        if age_ns > max_age_ns:
            raise InferenceRefused(
                STALE_OBSERVATION, f"age {age_ns} ns > {max_age_ns} ns"
            )
        state = self._state(observation)
        if self.settings.require_measured_state and str(observation.truth) != "measured":
            raise InferenceRefused(
                UNMEASURED_STATE,
                f"observation truth is {observation.truth!r}, not 'measured'",
            )
        self._check_rate(now)
        raw = self._predict(observation)
        positions, clamped = self._bound(raw)
        self._check_steps(state, positions)
        self._last_ns = now
        interval = self.settings.step_interval_ns
        return IntentProposal(
            artifact_sha256=self.artifact.sha256,
            profile_id=self.profile.id,
            profile_version=self.profile.version,
            joint_names=self._limits.names,
            units=self._limits.units,
            positions=positions,
            raw_positions=raw,
            clamped=clamped,
            step_interval_ns=interval,
            max_velocity_rad_s=self.settings.max_velocity_rad_s,
            duration_s=self.settings.duration_s,
            observation_timestamp_ns=timestamp,
            created_at_ns=now,
        )

    def _clock(self, observation: Observation, now_ns: int) -> tuple[int, int]:
        try:
            now = int(now_ns)
            timestamp = int(observation.timestamp_ns)
        except (TypeError, ValueError) as exc:
            raise InferenceRefused(
                INVALID_CLOCK, "now_ns and timestamp_ns must be integers"
            ) from exc
        if now <= 0 or timestamp <= 0:
            raise InferenceRefused(
                INVALID_CLOCK, "now_ns and timestamp_ns must be positive"
            )
        if timestamp > now:
            raise InferenceRefused(
                FUTURE_OBSERVATION,
                f"timestamp {timestamp} ns is after now {now} ns",
            )
        return now, timestamp

    def _state(self, observation: Observation) -> tuple[float, ...]:
        try:
            state = tuple(float(value) for value in observation.state)
        except (TypeError, ValueError) as exc:
            raise InferenceRefused(
                INVALID_STATE, "observation.state must be a sequence of numbers"
            ) from exc
        if len(state) != len(self._limits.names):
            raise InferenceRefused(
                INVALID_STATE,
                f"state has {len(state)} values, profile expects "
                f"{len(self._limits.names)}",
            )
        if not all(math.isfinite(value) for value in state):
            raise InferenceRefused(
                INVALID_STATE, "observation.state has a non-finite value"
            )
        return state

    def _check_rate(self, now_ns: int) -> None:
        if self._last_ns is None:
            return
        min_interval_ns = int(round(1_000_000_000 / float(self.settings.max_rate_hz)))
        elapsed = now_ns - self._last_ns
        if elapsed < min_interval_ns:
            raise InferenceRefused(
                RATE_EXCEEDED,
                f"{elapsed} ns since the last proposal < {min_interval_ns} ns",
            )

    def _predict(self, observation: Observation) -> tuple[tuple[float, ...], ...]:
        try:
            raw = self.policy.predict_chunk(observation)
        except InferenceRefused:
            raise
        except Exception as exc:  # the policy is external; any failure is closed
            raise InferenceRefused(
                POLICY_ERROR, f"{type(exc).__name__}: {exc}"
            ) from exc
        try:
            rows = tuple(tuple(float(value) for value in row) for row in raw)
        except (TypeError, ValueError) as exc:
            raise InferenceRefused(
                INVALID_ACTION,
                "action chunk must be a sequence of numeric rows",
            ) from exc
        expected = int(self.settings.expected_chunk_size)
        if len(rows) != expected:
            raise InferenceRefused(
                INVALID_ACTION,
                f"action chunk has {len(rows)} steps, expected {expected}",
            )
        dims = len(self._limits.names)
        for step, row in enumerate(rows):
            if len(row) != dims:
                raise InferenceRefused(
                    INVALID_ACTION,
                    f"action step {step} has {len(row)} dims, expected {dims}",
                )
            if not all(math.isfinite(value) for value in row):
                raise InferenceRefused(
                    INVALID_ACTION, f"action step {step} has a non-finite value"
                )
        return rows

    def _bound(
        self, raw: tuple[tuple[float, ...], ...]
    ) -> tuple[tuple[tuple[float, ...], ...], tuple[tuple[bool, ...], ...]]:
        positions: list[tuple[float, ...]] = []
        clamped: list[tuple[bool, ...]] = []
        for row in raw:
            values: list[float] = []
            flags: list[bool] = []
            for dim, value in enumerate(row):
                lower = self._limits.lower[dim]
                upper = self._limits.upper[dim]
                flag = False
                if value < lower:
                    value = lower
                    flag = True
                elif value > upper:
                    value = upper
                    flag = True
                values.append(value)
                flags.append(flag)
            positions.append(tuple(values))
            clamped.append(tuple(flags))
        return tuple(positions), tuple(clamped)

    def _check_steps(
        self,
        state: tuple[float, ...],
        positions: tuple[tuple[float, ...], ...],
    ) -> None:
        previous = state
        for step, row in enumerate(positions):
            for dim, value in enumerate(row):
                if dim == self._limits.gripper_index:
                    bound = float(self.settings.max_gripper_step_m)
                else:
                    bound = float(self.settings.max_step_rad)
                delta = abs(value - previous[dim])
                if delta > bound + 1e-9:
                    raise InferenceRefused(
                        STEP_TOO_LARGE,
                        f"step {step} dim {dim} delta {delta:.6g} > {bound}",
                    )
            previous = row


__all__ = ["InferenceCore"]
