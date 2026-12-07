"""JCR-MMR-002 VLA inference controller over the bridge.

The controller owns one VLA session and lease, requests an observation, runs a
policy predictor, projects the action chunk and submits it to JCR-MMR-002. JCR-MMR-002 keeps
safety, admission and timing authority; this module never talks to motors and
never substitutes local safety checks for the bridge's decisions.

Phase A: the controller is exercised against a fake bridge and a fake
predictor. A real ``lerobot.inference.PolicyRunner`` can be passed as the
predictor (see ``inference.jcr_mmr_002_loader``); its default execution mode is CHUNK.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from threading import Thread
from typing import Any, Callable, Mapping, Protocol, Sequence

import numpy as np

from ..jcr_mmr_002_order import B3_ACTION_FIELDS
from .jcr_mmr_002_bridge import JcrMmr002BridgeClient, JcrMmr002BridgeError
from .jcr_mmr_002_policy import (
    action_chunk_from_canonical,
    bridge_state_vector,
    observation_from_frame,
)

JcrMmr002_ACTION_DOMAIN = "JOINT_POSITION"
JcrMmr002_ACTION_UNITS = {
    "dual_arm_joint_position": "rad",
    "left_gripper.opening": "normalized_0_1",
    "right_gripper.opening": "normalized_0_1",
}
JcrMmr002_REQUIRED_DOMAIN_MASK = 60  # left arm 4 + right arm 8 + both grippers 16 + 32


class JcrMmr002RuntimeError(RuntimeError):
    """Base error for one JCR-MMR-002 inference attempt."""


class JcrMmr002Faulted(JcrMmr002RuntimeError):
    """A previous failure latched the controller; clear the fault first."""


class JcrMmr002NotReady(JcrMmr002RuntimeError):
    """JCR-MMR-002 has no fresh observation yet; this is not latched as a fault."""


class JcrMmr002SafetyStop(JcrMmr002RuntimeError):
    """JCR-MMR-002 reports a safety stop or the safety query failed."""


class JcrMmr002LeaseError(JcrMmr002RuntimeError):
    """The VLA lease could not be acquired or renewed."""


class JcrMmr002ObservationError(JcrMmr002RuntimeError):
    """The observation is incomplete, misaligned or missing media."""


class JcrMmr002PolicyOutputError(JcrMmr002RuntimeError):
    """The predictor returned no usable action chunk."""


class JcrMmr002InferenceTimeout(JcrMmr002RuntimeError):
    """Prediction exceeded its budget; a fresh predictor is required."""


class JcrMmr002ActionRejected(JcrMmr002RuntimeError):
    """JCR-MMR-002 rejected the submitted action chunk."""

    def __init__(self, ack: Mapping[str, Any], action_chunk: Mapping[str, Any]):
        self.ack = dict(ack)
        self.action_chunk = dict(action_chunk)
        status = self.ack.get("status_code", "UNKNOWN")
        super().__init__(f"JCR-MMR-002 rejected action: {status}")


class JcrMmr002Predictor(Protocol):
    def predict(self, observation: Any) -> Any: ...


@dataclass(frozen=True)
class JcrMmr002PolicyIdentity:
    """Identity of the policy deployment, sent with every action chunk."""

    policy_id: str
    checkpoint: str
    processor_version: str
    action_domain_mask: int = JcrMmr002_REQUIRED_DOMAIN_MASK

    def __post_init__(self) -> None:
        for name in ("policy_id", "checkpoint", "processor_version"):
            if not str(getattr(self, name)).strip():
                raise ValueError(f"{name} must be non-empty")
        if self.action_domain_mask <= 0:
            raise ValueError("action_domain_mask must be positive")


@dataclass(frozen=True)
class JcrMmr002RuntimeSample:
    """One timing sample, structurally compatible with ``JcrMmr002InferenceSample``."""

    observation_id: int
    sequence_id: int
    accepted: bool
    observation_age_s: float
    media_skew_s: float
    bridge_s: float
    media_s: float
    prediction_s: float
    submit_s: float
    total_s: float


@dataclass(frozen=True)
class JcrMmr002InferenceResult:
    observation_id: int
    sequence_id: int
    session_id: int
    action_chunk: dict[str, Any]
    ack: dict[str, Any]
    observation: dict[str, Any]
    source_timestamp_ns: int
    deadline_ns: int
    timings: dict[str, float]
    submitted: bool = True


class JcrMmr002VlaController:
    """One VLA session over a JCR-MMR-002 bridge connection."""

    def __init__(
        self,
        client: JcrMmr002BridgeClient,
        predictor: JcrMmr002Predictor,
        media_fetcher: Callable[[Mapping[str, Any]], np.ndarray],
        identity: JcrMmr002PolicyIdentity,
        *,
        camera_map: Mapping[str, str],
        image_size: tuple[int, int] = (224, 224),
        required_domain_mask: int = JcrMmr002_REQUIRED_DOMAIN_MASK,
        optional_domain_mask: int = 0,
        lease_scope: str = "TASK",
        lease_ns: int = 5_000_000_000,
        manage_lease: bool = True,
        action_interval_s: float = 0.05,
        deadline_budget_s: float = 0.5,
        predict_timeout_s: float | None = None,
        safety_check: bool = True,
        renew_lease_each_step: bool = True,
        session_name: str = "jcheng-jcr-mmr-002-vla",
        client_name: str = "jcheng-learning",
        source: str = "VLA",
        role: str = "VLA_POLICY",
        metrics: Any | None = None,
    ):
        if not camera_map:
            raise ValueError("camera_map must not be empty")
        if len(set(camera_map.values())) != len(camera_map):
            raise ValueError("camera_map roles must be unique")
        height, width = (int(value) for value in image_size)
        if height <= 0 or width <= 0:
            raise ValueError("image_size must be positive")
        if required_domain_mask <= 0:
            raise ValueError("required_domain_mask must be positive")
        if lease_ns <= 0:
            raise ValueError("lease_ns must be positive")
        if action_interval_s <= 0:
            raise ValueError("action_interval_s must be positive")
        if deadline_budget_s <= 0:
            raise ValueError("deadline_budget_s must be positive")
        if predict_timeout_s is not None and predict_timeout_s <= 0:
            raise ValueError("predict_timeout_s must be positive")

        self.client = client
        self.predictor = predictor
        self.media_fetcher = media_fetcher
        self.identity = identity
        self.camera_map = dict(camera_map)
        self.image_size = (height, width)
        self.required_domain_mask = int(required_domain_mask)
        self.optional_domain_mask = int(optional_domain_mask)
        self.lease_scope = lease_scope
        self.lease_ns = int(lease_ns)
        self.manage_lease = bool(manage_lease)
        self.action_interval_s = float(action_interval_s)
        self.deadline_budget_s = float(deadline_budget_s)
        self.predict_timeout_s = predict_timeout_s
        self.safety_check = bool(safety_check)
        self.renew_lease_each_step = bool(renew_lease_each_step)
        self.session_name = session_name
        self.client_name = client_name
        self.source = source
        self.role = role
        self.metrics = metrics

        self.lease_id: int | None = None
        self.session_id: int | None = None
        self.client_id = 0
        self.last_observation_id = 0
        self.capabilities: dict[str, Any] = {}
        self._fault: str | None = None
        self._sequence = 0

    # -- lifecycle -----------------------------------------------------

    @property
    def connected(self) -> bool:
        return self.session_id is not None

    @property
    def fault(self) -> str | None:
        return self._fault

    def clear_fault(self) -> None:
        """Clear a latched fault after safety/lease has been re-established.

        After a prediction timeout the old worker may still be running, so the
        caller must create a fresh predictor before the next attempt.
        """
        self._fault = None

    def connect(self) -> None:
        if self.connected:
            return
        if not self.client.connected:
            self.client.connect()
        try:
            handshake = getattr(self.client, "handshake", None)
            if callable(handshake):
                handshake(
                    client_name=self.client_name,
                    source=self.source if self.manage_lease else "NONE",
                    role=self.role,
                    lease_bound=self.manage_lease,
                )
            self.capabilities = self.client.call("jcr-mmr-002.capabilities")
            if self.manage_lease:
                grant = self.client.call(
                    "jcr-mmr-002.lease.acquire",
                    {
                        "use": "vla",
                        "scope": self.lease_scope,
                        "required_domain_mask": self.required_domain_mask,
                        "optional_domain_mask": self.optional_domain_mask,
                        "lease_ns": self.lease_ns,
                    },
                )
                self.lease_id = int(grant["lease_id"])
                if self.lease_id <= 0:
                    raise JcrMmr002LeaseError("JCR-MMR-002 returned an invalid lease id")
            info = self.client.call(
                "jcr-mmr-002.session.begin",
                {
                    "lease_id": self.lease_id or 0,
                    "name": self.session_name,
                    "authorized_action_domain_mask": self.required_domain_mask
                    | self.optional_domain_mask,
                },
            )
            self.session_id = int(info["session_id"])
            self.client_id = int(info.get("control_client_id", 0))
            if self.session_id <= 0:
                raise JcrMmr002RuntimeError("JCR-MMR-002 returned an invalid VLA session id")
        except Exception:
            self._release_best_effort()
            raise

    def disconnect(self, *, close_client: bool = False) -> None:
        if self.session_id is not None and self.client.connected:
            try:
                self.client.call(
                    "jcr-mmr-002.session.end",
                    {"session_id": self.session_id, "reason": "controller shutdown"},
                )
            except JcrMmr002BridgeError:
                pass
            finally:
                self.session_id = None
        self._release_best_effort()
        if close_client:
            self.client.close()

    def _release_best_effort(self) -> None:
        if self.manage_lease and self.lease_id is not None and self.client.connected:
            try:
                self.client.call("jcr-mmr-002.lease.release", {"use": "vla", "lease_id": self.lease_id})
            except JcrMmr002BridgeError:
                pass
        self.lease_id = None

    def __enter__(self) -> JcrMmr002VlaController:
        self.connect()
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.disconnect(close_client=True)

    # -- one step ------------------------------------------------------

    def infer_once(
        self,
        *,
        task: str,
        mode: str = "latest",
        after_observation_id: int = 0,
        sequence_id: int | None = None,
        submit: bool = True,
    ) -> JcrMmr002InferenceResult:
        if not self.connected:
            raise JcrMmr002RuntimeError("JCR-MMR-002 VLA controller is not connected")
        if self._fault is not None:
            raise JcrMmr002Faulted(f"JCR-MMR-002 inference is faulted: {self._fault}")
        if not isinstance(task, str):
            raise ValueError("task must be a string")

        step_started = time.monotonic()
        safety_s = 0.0
        if self.renew_lease_each_step:
            self._renew_lease()
        if self.safety_check:
            safety_started = time.monotonic()
            self._check_safety()
            safety_s = time.monotonic() - safety_started

        request_started_ns = time.monotonic_ns()
        observation_started = time.monotonic()
        try:
            observation = self.client.call(
                "jcr-mmr-002.vla.observation",
                {
                    "mode": mode,
                    "after_observation_id": int(after_observation_id),
                    "required_domain_mask": self.required_domain_mask,
                    "authorized_action_domain_mask": self.required_domain_mask
                    | self.optional_domain_mask,
                    "required_media_sensors": list(self.camera_map),
                },
            )
        except JcrMmr002BridgeError as exc:
            if exc.code == "NOT_READY":
                self._metric("record_not_ready")
                raise JcrMmr002NotReady(f"JCR-MMR-002 observation is not ready: {exc.detail}") from exc
            self._metric("record_failure", "observation")
            self._trip(f"observation failed: {exc.code}")
            raise
        observation_s = time.monotonic() - observation_started
        observation_received = time.monotonic()

        prepare_started = time.monotonic()
        try:
            observation_id, anchor_ns, snapshot = self._prepare_observation(observation, task)
        except JcrMmr002ObservationError as exc:
            self._metric("record_failure", "media")
            self._trip(str(exc))
            raise
        media_s = time.monotonic() - prepare_started
        self.last_observation_id = observation_id

        bridge_ns = int(observation.get("bridge_timestamp_ns", anchor_ns))
        served_ns = int(observation.get("served_timestamp_ns", anchor_ns))
        age_at_serve = max(0.0, (bridge_ns - anchor_ns) / 1_000_000_000)
        media_skew_s = self._media_skew_s(observation, anchor_ns)

        prediction_started = time.monotonic()
        actions = self._predict(snapshot)
        prediction_s = time.monotonic() - prediction_started
        observation_age_s = age_at_serve + max(0.0, prediction_started - observation_received)

        source_timestamp_ns = max(
            anchor_ns, bridge_ns + (time.monotonic_ns() - request_started_ns)
        )
        deadline_ns = source_timestamp_ns + int(self.deadline_budget_s * 1_000_000_000)
        sequence = self._next_sequence() if sequence_id is None else int(sequence_id)
        if sequence <= 0:
            raise ValueError("sequence_id must be positive")
        try:
            chunk = action_chunk_from_canonical(
                actions,
                action_fields=B3_ACTION_FIELDS,
                action_interval_s=self.action_interval_s,
                observation_id=observation_id,
                sequence_id=sequence,
                session_id=int(self.session_id or 0),
                action_source_timestamp_ns=source_timestamp_ns,
                deadline_ns=deadline_ns,
                client_id=self.client_id or None,
                lease_id=self.lease_id,
                policy={
                    "policy_id": self.identity.policy_id,
                    "checkpoint": self.identity.checkpoint,
                    "processor_version": self.identity.processor_version,
                    "action_domain_mask": self.identity.action_domain_mask,
                },
                action_domain=JcrMmr002_ACTION_DOMAIN,
                units=JcrMmr002_ACTION_UNITS,
            )
        except (TypeError, ValueError) as exc:
            self._metric("record_failure", "projection")
            self._trip(f"policy output invalid: {exc}")
            raise JcrMmr002PolicyOutputError(f"policy output cannot be projected: {exc}") from exc

        if not submit:
            total_s = time.monotonic() - step_started
            return JcrMmr002InferenceResult(
                observation_id=observation_id,
                sequence_id=sequence,
                session_id=int(self.session_id or 0),
                action_chunk=chunk,
                ack={},
                observation=dict(observation),
                source_timestamp_ns=source_timestamp_ns,
                deadline_ns=deadline_ns,
                timings={
                    "safety_s": safety_s,
                    "observation_s": observation_s,
                    "media_s": media_s,
                    "prediction_s": prediction_s,
                    "submit_s": 0.0,
                    "total_s": total_s,
                    "observation_age_s": observation_age_s,
                    "media_skew_s": media_skew_s,
                },
                submitted=False,
            )

        submit_started = time.monotonic()
        try:
            ack = self.client.call("jcr-mmr-002.action.submit", chunk)
        except JcrMmr002BridgeError as exc:
            self._metric("record_failure", "submit")
            self._trip(f"action submit failed: {exc.code}")
            raise
        submit_s = time.monotonic() - submit_started
        total_s = time.monotonic() - step_started

        if not ack.get("accepted"):
            self._record_sample(
                observation_id, sequence, False, observation_age_s, media_skew_s,
                observation_s + safety_s, media_s, prediction_s, submit_s, total_s,
            )
            self._trip(f"JCR-MMR-002 rejected action: {ack.get('status_code', 'UNKNOWN')}")
            raise JcrMmr002ActionRejected(ack, chunk)
        if int(ack.get("sequence_id", -1)) != sequence or int(
            ack.get("observation_id", -1)
        ) != observation_id:
            self._metric("record_failure", "ack")
            self._trip("JCR-MMR-002 ack correlation mismatch")
            raise JcrMmr002RuntimeError("JCR-MMR-002 ack does not match the submitted sequence/observation")

        self._record_sample(
            observation_id, sequence, True, observation_age_s, media_skew_s,
            observation_s + safety_s, media_s, prediction_s, submit_s, total_s,
        )
        return JcrMmr002InferenceResult(
            observation_id=observation_id,
            sequence_id=sequence,
            session_id=int(self.session_id or 0),
            action_chunk=chunk,
            ack=dict(ack),
            observation=dict(observation),
            source_timestamp_ns=source_timestamp_ns,
            deadline_ns=deadline_ns,
            timings={
                "safety_s": safety_s,
                "observation_s": observation_s,
                "media_s": media_s,
                "prediction_s": prediction_s,
                "submit_s": submit_s,
                "total_s": total_s,
                "observation_age_s": observation_age_s,
                "media_skew_s": media_skew_s,
                "served_ns": float(served_ns),
            },
        )

    def infer_next(
        self,
        *,
        task: str,
        after_observation_id: int | None = None,
        timeout_s: float,
        poll_s: float = 0.05,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        submit: bool = True,
    ) -> JcrMmr002InferenceResult | None:
        """Poll for a newer observation and infer once.

        A JCR-MMR-002 ``NOT_READY`` response is the normal non-blocking result and does
        not latch a fault. Returns ``None`` when no newer observation arrives
        before ``timeout_s``.
        """
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("timeout_s must be finite and positive")
        if not math.isfinite(poll_s) or poll_s <= 0:
            raise ValueError("poll_s must be finite and positive")
        after = self.last_observation_id if after_observation_id is None else int(after_observation_id)
        deadline = clock() + timeout_s
        while True:
            try:
                return self.infer_once(
                    task=task,
                    mode="next",
                    after_observation_id=after,
                    submit=submit,
                )
            except JcrMmr002NotReady:
                pass
            if clock() >= deadline:
                return None
            sleep(min(poll_s, max(0.0, deadline - clock())))

    def cancel(self, sequence_id: int) -> dict[str, Any]:
        if not self.connected:
            raise JcrMmr002RuntimeError("JCR-MMR-002 VLA controller is not connected")
        return self.client.call("jcr-mmr-002.action.cancel", {"sequence_id": int(sequence_id)})

    def status(self, sequence_id: int) -> dict[str, Any]:
        if not self.connected:
            raise JcrMmr002RuntimeError("JCR-MMR-002 VLA controller is not connected")
        return self.client.call("jcr-mmr-002.action.status", {"sequence_id": int(sequence_id)})

    # -- internals -----------------------------------------------------

    def _metric(self, name: str, *args: Any) -> None:
        if self.metrics is not None:
            method = getattr(self.metrics, name, None)
            if callable(method):
                method(*args)

    def _record_sample(self, *args: Any) -> None:
        if self.metrics is not None:
            method = getattr(self.metrics, "record", None)
            if callable(method):
                method(JcrMmr002RuntimeSample(*args))

    def _trip(self, reason: str) -> None:
        if self._fault is None:
            self._fault = reason

    def _next_sequence(self) -> int:
        self._sequence += 1
        return self._sequence

    def _media_skew_s(self, observation: Mapping[str, Any], anchor_ns: int) -> float:
        skew = 0.0
        for item in observation.get("media", []):
            media = item.get("media") if isinstance(item, Mapping) else None
            if isinstance(media, Mapping):
                capture = int(media.get("capture_timestamp_ns", 0) or 0)
                if capture:
                    skew = max(skew, abs(anchor_ns - capture) / 1_000_000_000)
        return skew

    def _check_safety(self) -> None:
        try:
            safety = self.client.call("jcr-mmr-002.safety")
        except JcrMmr002BridgeError as exc:
            self._metric("record_failure", "safety")
            self._trip(f"safety query failed: {exc.code}")
            raise JcrMmr002SafetyStop(f"safety query failed: {exc}") from exc
        blocked = (
            bool(safety.get("motion_blocked"))
            or safety.get("software_estop") != "NORMAL"
            or bool(safety.get("physical_estop_active"))
        )
        if blocked:
            detail = (
                f"estop={safety.get('software_estop')} "
                f"blocked={safety.get('motion_blocked')} "
                f"physical={safety.get('physical_estop_active')}"
            )
            self._trip(f"JCR-MMR-002 safety stop: {detail}")
            raise JcrMmr002SafetyStop(f"JCR-MMR-002 safety stop: {detail}")

    def _renew_lease(self) -> None:
        if not self.manage_lease or self.lease_id is None:
            return
        try:
            self.client.call(
                "jcr-mmr-002.lease.renew",
                {"use": "vla", "lease_id": self.lease_id, "lease_ns": self.lease_ns},
            )
        except JcrMmr002BridgeError as exc:
            self._metric("record_failure", "lease")
            self._trip(f"lease renew failed: {exc.code}")
            raise JcrMmr002LeaseError(f"JCR-MMR-002 VLA lease renewal failed: {exc}") from exc

    def _predict(self, snapshot: Any) -> np.ndarray:
        if self.predict_timeout_s is None:
            try:
                result = self.predictor.predict(snapshot)
            except Exception as exc:
                self._metric("record_failure", "prediction")
                self._trip(f"policy prediction failed: {type(exc).__name__}")
                raise JcrMmr002PolicyOutputError(f"policy prediction failed: {exc}") from exc
            return self._actions(result)
        box: dict[str, Any] = {}

        def run() -> None:
            try:
                box["result"] = self.predictor.predict(snapshot)
            except Exception as exc:
                box["error"] = exc

        worker = Thread(target=run, name="jcr-mmr-002-policy-predict", daemon=True)
        worker.start()
        worker.join(self.predict_timeout_s)
        if worker.is_alive():
            self._metric("record_failure", "prediction_timeout")
            self._trip(f"policy prediction exceeded {self.predict_timeout_s:g}s")
            raise JcrMmr002InferenceTimeout(
                f"policy prediction exceeded {self.predict_timeout_s:g}s"
            )
        if "error" in box:
            exc = box["error"]
            self._metric("record_failure", "prediction")
            self._trip(f"policy prediction failed: {type(exc).__name__}")
            raise JcrMmr002PolicyOutputError(f"policy prediction failed: {exc}") from exc
        if "result" not in box:
            self._metric("record_failure", "prediction")
            self._trip("policy prediction returned no chunk")
            raise JcrMmr002PolicyOutputError("policy prediction returned no chunk")
        return self._actions(box["result"])

    @staticmethod
    def _actions(result: Any) -> np.ndarray:
        value = getattr(result, "canonical_actions", result)
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        return np.asarray(value, dtype=np.float32)

    def _prepare_observation(
        self, observation: Mapping[str, Any], task: str
    ) -> tuple[int, int, Any]:
        if int(observation.get("session_id", 0)) != int(self.session_id or 0):
            raise JcrMmr002ObservationError("JCR-MMR-002 observation belongs to a different VLA session")
        observation_id = int(observation.get("observation_id", 0))
        anchor_ns = int(observation.get("anchor_timestamp_ns", 0))
        if observation_id <= 0 or anchor_ns <= 0:
            raise JcrMmr002ObservationError(
                "JCR-MMR-002 observation is missing observation_id/anchor_timestamp_ns"
            )
        robot = observation.get("robot")
        if not isinstance(robot, Mapping) or not robot.get("complete"):
            raise JcrMmr002ObservationError("JCR-MMR-002 observation is not complete")
        required = self.required_domain_mask | self.optional_domain_mask
        if int(robot.get("required_domain_mask", 0)) & required != required:
            raise JcrMmr002ObservationError("JCR-MMR-002 observation did not cover the required action domains")
        authorized = int(observation.get("authorized_action_domain_mask", 0))
        if authorized & self.identity.action_domain_mask != self.identity.action_domain_mask:
            raise JcrMmr002ObservationError("JCR-MMR-002 session does not authorize the policy action domains")
        try:
            state = bridge_state_vector(robot.get("state", {}), order="b3")
        except ValueError as exc:
            raise JcrMmr002ObservationError(f"JCR-MMR-002 observation state is invalid: {exc}") from exc

        images: dict[str, np.ndarray] = {}
        for item in observation.get("media", []):
            media = item.get("media") if isinstance(item, Mapping) else None
            if not isinstance(media, Mapping):
                raise JcrMmr002ObservationError("JCR-MMR-002 media entry is malformed")
            sensor = str(media.get("sensor_id", ""))
            if sensor not in self.camera_map:
                continue
            if sensor in images:
                raise JcrMmr002ObservationError(f"JCR-MMR-002 returned duplicate media for {sensor}")
            capture_ns = int(media.get("capture_timestamp_ns", 0) or 0)
            if capture_ns <= 0 or capture_ns > anchor_ns:
                raise JcrMmr002ObservationError(
                    f"JCR-MMR-002 media {sensor} is missing or captured after the observation anchor"
                )
            try:
                image = np.asarray(self.media_fetcher(media))
            except Exception as exc:
                raise JcrMmr002ObservationError(f"cannot fetch JCR-MMR-002 media {sensor}: {exc}") from exc
            expected = (self.image_size[0], self.image_size[1], 3)
            if image.shape != expected or image.dtype != np.uint8:
                raise JcrMmr002ObservationError(
                    f"JCR-MMR-002 media {sensor} must be {expected} uint8, got {image.shape}/{image.dtype}"
                )
            images[self.camera_map[sensor]] = image
        missing = [sensor for sensor in self.camera_map if self.camera_map[sensor] not in images]
        if missing:
            raise JcrMmr002ObservationError(f"JCR-MMR-002 observation is missing media for {missing}")
        try:
            snapshot = observation_from_frame(
                state,
                images,
                task,
                anchor_ns / 1_000_000_000,
                state_fields=B3_ACTION_FIELDS,
                observation_id=str(observation_id),
            )
        except ValueError as exc:
            raise JcrMmr002ObservationError(f"JCR-MMR-002 observation cannot be assembled: {exc}") from exc
        return observation_id, anchor_ns, self._policy_snapshot(snapshot)

    @staticmethod
    def _policy_snapshot(snapshot: Any) -> Any:
        """Use lerobot's ObservationSnapshot when it is installed.

        The pure policy adapter returns its own dataclass; a real
        ``PolicyRunner`` expects the upstream type (it reads ``task_version``
        and freezes camera buffers).
        """
        try:
            from lerobot.inference import ObservationSnapshot
        except ImportError:
            return snapshot
        return ObservationSnapshot(
            features=snapshot.features,
            capture_time=snapshot.capture_time,
            task=snapshot.task,
            observation_id=snapshot.observation_id,
        )


__all__ = [
    "JcrMmr002ActionRejected",
    "JcrMmr002Faulted",
    "JcrMmr002InferenceResult",
    "JcrMmr002InferenceTimeout",
    "JcrMmr002LeaseError",
    "JcrMmr002NotReady",
    "JcrMmr002ObservationError",
    "JcrMmr002PolicyIdentity",
    "JcrMmr002PolicyOutputError",
    "JcrMmr002RuntimeError",
    "JcrMmr002RuntimeSample",
    "JcrMmr002SafetyStop",
    "JcrMmr002VlaController",
]
