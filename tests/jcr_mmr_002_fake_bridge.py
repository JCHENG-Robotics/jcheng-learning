"""Deterministic in-process JCR-MMR-002 bridge for Phase A controller tests.

It implements the line-delimited JSON-RPC subset the controller uses:
``jcr-mmr-002.bridge.hello``, ``jcr-mmr-002.capabilities``, ``jcr-mmr-002.lease.*``,
``jcr-mmr-002.session.*``, ``jcr-mmr-002.safety``, ``jcr-mmr-002.vla.observation`` and
``jcr-mmr-002.action.*``. It never touches hardware.
"""

from __future__ import annotations

import json
import socketserver
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


SOURCE_VALUES = {"NONE", "DEBUG", "VLA", "TELEOP", "TASK", "SAFETY", "SESSION_HOLD"}
ROLE_VALUES = {
    "OBSERVER",
    "MANUAL_CONTROL",
    "TELEOP_SESSION",
    "VLA_POLICY",
    "BODY_POSTURE",
    "NAVIGATION",
    "COMPONENT_CONTROL",
    "COMPONENT_TEST",
    "SESSION_HOLD",
    "SAFETY",
}


def fake_observation(
    *,
    observation_id: int = 101,
    anchor_ns: int = 1_000_000_000,
    sensors: tuple[str, ...] = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"),
    left: list[float] | None = None,
    right: list[float] | None = None,
    left_gripper: float = 0.1,
    right_gripper: float = 0.2,
) -> dict[str, Any]:
    state = {
        "left_arm": {"position": list(left if left is not None else [0.0] * 7)},
        "right_arm": {"position": list(right if right is not None else [0.0] * 7)},
        "left_gripper": {"opening": left_gripper},
        "right_gripper": {"opening": right_gripper},
    }
    media = [
        {
            "media": {
                "sensor_id": sensor,
                "capture_timestamp_ns": anchor_ns - 50_000_000,
                "uri": f"media://{sensor}/0.jpg",
            }
        }
        for sensor in sensors
    ]
    return {
        "observation_id": observation_id,
        "anchor_timestamp_ns": anchor_ns,
        "bridge_timestamp_ns": anchor_ns,
        "served_timestamp_ns": anchor_ns,
        "authorized_action_domain_mask": 60,
        "robot": {
            "complete": True,
            "required_domain_mask": 60,
            "state": state,
        },
        "media": media,
    }


@dataclass
class FakeBridgeState:
    observation: dict[str, Any] = field(default_factory=fake_observation)
    safety: dict[str, Any] = field(
        default_factory=lambda: {
            "motion_blocked": False,
            "software_estop": "NORMAL",
            "physical_estop_active": False,
        }
    )
    ack_mode: str = "accept"  # accept | reject | mismatch | error
    observation_mode: str = "ok"  # ok | not_ready
    not_ready_times: int = 0
    lease_id: int = 100
    session_id: int = 7
    control_client_id: int = 3
    bad_response_id: bool = False
    hello: dict[str, Any] | None = None
    calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    submitted: list[dict[str, Any]] = field(default_factory=list)

    def methods(self) -> list[str]:
        return [method for method, _ in self.calls]


class _FakeError(Exception):
    def __init__(self, code: str, message: str = ""):
        self.code = code
        self.message = message or code


class _Handler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        for raw in self.rfile:
            if not raw.strip():
                continue
            request = json.loads(raw)
            state: FakeBridgeState = self.server.state  # type: ignore[attr-defined]
            method = str(request.get("method", ""))
            params = request.get("params") or {}
            state.calls.append((method, dict(params)))
            response: dict[str, Any] = {"jsonrpc": "2.0", "id": request.get("id")}
            if state.bad_response_id:
                response["id"] = int(request.get("id", 0)) + 1
            try:
                response["result"] = self._dispatch(method, params, state)
            except _FakeError as exc:
                response["error"] = {
                    "code": -32000,
                    "message": exc.message,
                    "data": {"code": exc.code},
                }
            self.wfile.write((json.dumps(response) + "\n").encode("utf-8"))
            self.wfile.flush()

    @staticmethod
    def _dispatch(method: str, params: dict[str, Any], state: FakeBridgeState) -> dict[str, Any]:
        if method == "jcr-mmr-002.bridge.hello":
            state.hello = dict(params)
            source = params.get("source")
            role = params.get("role")
            lease_bound = bool(params.get("lease_bound", False))
            if source is not None and source not in SOURCE_VALUES:
                raise _FakeError("INVALID_REQUEST", "hello.source is invalid")
            if not lease_bound and source not in (None, "NONE"):
                raise _FakeError("INVALID_REQUEST", "non-lease-bound clients must use source NONE")
            if role is not None and role not in ROLE_VALUES:
                raise _FakeError("INVALID_REQUEST", "hello.role is invalid")
            return {
                "client_id": 7,
                "client_name": params.get("client_name", ""),
                "lease_bound": lease_bound,
                "role": role,
                "source": source,
                "schema_version": "ercs.crosslayer.v1",
            }
        if method == "jcr-mmr-002.capabilities":
            return {
                "schema_version": "ercs.crosslayer.v1",
                "capabilities": {
                    "schema": "jcr_mmr_002_control_capabilities_v2",
                    "enabled_domain_mask": 60,
                    "hardware_domain_mask": 0,
                    "simulation_domain_mask": 60,
                },
                "methods": [
                    "jcr-mmr-002.bridge.hello",
                    "jcr-mmr-002.capabilities",
                    "jcr-mmr-002.lease.acquire",
                    "jcr-mmr-002.lease.renew",
                    "jcr-mmr-002.lease.release",
                    "jcr-mmr-002.session.begin",
                    "jcr-mmr-002.session.end",
                    "jcr-mmr-002.safety",
                    "jcr-mmr-002.vla.observation",
                    "jcr-mmr-002.action.submit",
                    "jcr-mmr-002.action.status",
                    "jcr-mmr-002.action.cancel",
                ],
            }
        if method == "jcr-mmr-002.lease.acquire":
            return {"lease_id": state.lease_id, "lease_ns": params.get("lease_ns", 0)}
        if method == "jcr-mmr-002.lease.renew":
            if int(params.get("lease_id", 0)) != state.lease_id:
                raise _FakeError("LEASE_INVALID", "lease id does not match")
            return {"lease_id": state.lease_id, "renewed": True}
        if method == "jcr-mmr-002.lease.release":
            return {"released": True}
        if method == "jcr-mmr-002.session.begin":
            return {
                "session_id": state.session_id,
                "control_client_id": state.control_client_id,
            }
        if method == "jcr-mmr-002.session.end":
            return {"ended": True}
        if method == "jcr-mmr-002.safety":
            return dict(state.safety)
        if method == "jcr-mmr-002.vla.observation":
            if state.not_ready_times > 0:
                state.not_ready_times -= 1
                raise _FakeError("NOT_READY", "no fresh observation")
            if state.observation_mode == "not_ready":
                raise _FakeError("NOT_READY", "no fresh observation")
            observation = json.loads(json.dumps(state.observation))
            observation["session_id"] = state.session_id
            return observation
        if method in ("jcr-mmr-002.action.submit", "jcr-mmr-002.vla.action.submit"):
            state.submitted.append(dict(params))
            if state.ack_mode == "reject":
                return {"accepted": False, "status_code": "STALE"}
            if state.ack_mode == "mismatch":
                return {
                    "accepted": True,
                    "sequence_id": int(params.get("sequence_id", 0)) + 1,
                    "observation_id": int(params.get("based_on_observation_id", 0)),
                }
            if state.ack_mode == "error":
                raise _FakeError("LEASED", "action admission refused")
            return {
                "accepted": True,
                "sequence_id": int(params.get("sequence_id", 0)),
                "observation_id": int(params.get("based_on_observation_id", 0)),
            }
        if method == "jcr-mmr-002.action.status":
            return {"sequence_id": int(params.get("sequence_id", 0)), "status": "EXECUTING"}
        if method == "jcr-mmr-002.action.cancel":
            return {"sequence_id": int(params.get("sequence_id", 0)), "canceled": True}
        raise _FakeError("UNKNOWN_METHOD", method)


class _Server(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True

    def __init__(self, path: str, state: FakeBridgeState):
        self.state = state
        super().__init__(path, _Handler)


class FakeJcrMmr002Bridge:
    """Start/stop a fake bridge on a temporary Unix socket."""

    def __init__(self, state: FakeBridgeState | None = None):
        self.state = state or FakeBridgeState()
        self._dir = tempfile.TemporaryDirectory(prefix="fake-jcr-mmr-002-bridge-")
        self.path = str(Path(self._dir.name) / "bridge.sock")
        self._server = _Server(self.path, self.state)
        self._thread = threading.Thread(
            target=self._server.serve_forever, name="fake-jcr-mmr-002-bridge", daemon=True
        )

    def start(self) -> FakeJcrMmr002Bridge:
        self._thread.start()
        return self

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)
        Path(self.path).unlink(missing_ok=True)
        self._dir.cleanup()

    def __enter__(self) -> FakeJcrMmr002Bridge:
        return self.start()

    def __exit__(self, *exc_info: Any) -> None:
        self.close()
