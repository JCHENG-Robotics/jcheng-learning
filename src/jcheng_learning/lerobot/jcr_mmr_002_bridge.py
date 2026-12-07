"""Minimal JCR-MMR-002 bridge JSON-RPC client (Unix socket, line-delimited JSON).

The JCR-MMR-002 bridge is a C++ service that owns the Native SDK, leases, safety and
action admission. This client only speaks its line-delimited JSON-RPC protocol
and never links or imports the Native SDK. It is transport-only: no policy, no
dataset and no device access.

Ported from B3 ``lerobot-jcr-mmr-002`` ``robots/jcr-mmr-002/bridge_client.py``; the
``ercs.crosslayer.v1`` schema version is sent with every request.
"""

from __future__ import annotations

import json
import socket
from typing import Any, Mapping

SCHEMA_VERSION = "ercs.crosslayer.v1"
DEFAULT_MAX_LINE_BYTES = 8 * 1024 * 1024


class JcrMmr002BridgeError(RuntimeError):
    """The bridge refused a request or the transport failed; ``code`` is stable."""

    def __init__(self, code: str, message: str):
        self.code = code
        self.detail = message
        super().__init__(f"{code}: {message}")


class JcrMmr002BridgeClient:
    """One JSON-RPC connection to a JCR-MMR-002 bridge Unix socket."""

    def __init__(
        self,
        endpoint: str,
        timeout_s: float = 3.0,
        *,
        max_line_bytes: int = DEFAULT_MAX_LINE_BYTES,
    ):
        if not endpoint:
            raise ValueError("endpoint must be a non-empty path")
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        if max_line_bytes <= 0:
            raise ValueError("max_line_bytes must be positive")
        self.endpoint = endpoint
        self.timeout_s = timeout_s
        self.max_line_bytes = max_line_bytes
        self._socket: socket.socket | None = None
        self._next_id = 1

    @property
    def connected(self) -> bool:
        return self._socket is not None

    def connect(self) -> None:
        if self._socket is not None:
            return
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout_s)
        try:
            sock.connect(self.endpoint)
        except OSError as exc:
            sock.close()
            raise JcrMmr002BridgeError("DISCONNECTED", f"cannot connect to {self.endpoint}: {exc}") from exc
        self._socket = sock

    def close(self) -> None:
        if self._socket is not None:
            try:
                self._socket.close()
            finally:
                self._socket = None

    def handshake(
        self,
        *,
        client_name: str = "",
        source: str = "",
        role: str = "",
        lease_bound: bool | None = None,
        session_token: str = "",
    ) -> dict[str, Any]:
        """Bind the connection to an explicit JCR-MMR-002 identity.

        Must be the first request on a fresh connection; omitting all fields
        leaves the bridge's default component-control identity.
        """
        params: dict[str, Any] = {}
        if client_name:
            params["client_name"] = client_name
        if source:
            params["source"] = source
        if role:
            params["role"] = role
        if lease_bound is not None:
            params["lease_bound"] = bool(lease_bound)
        if session_token:
            params["session_token"] = str(session_token)
        return self.call("jcr-mmr-002.bridge.hello", params)

    def call(self, method: str, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
        if self._socket is None:
            raise JcrMmr002BridgeError("DISCONNECTED", "bridge is not connected")
        if not isinstance(method, str) or not method:
            raise ValueError("method must be a non-empty string")
        request_id = self._next_id
        self._next_id += 1
        payload = {
            "jsonrpc": "2.0",
            "id": request_id,
            "method": method,
            "params": {"schema_version": SCHEMA_VERSION, **dict(params or {})},
        }
        try:
            self._socket.sendall(
                (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
            )
            line = self._read_line()
        except (OSError, TimeoutError) as exc:
            self.close()
            raise JcrMmr002BridgeError("DISCONNECTED", f"bridge transport failed: {exc}") from exc
        try:
            response = json.loads(line)
        except json.JSONDecodeError as exc:
            raise JcrMmr002BridgeError("PROTOCOL_ERROR", "bridge returned invalid JSON") from exc
        if not isinstance(response, dict):
            raise JcrMmr002BridgeError("PROTOCOL_ERROR", "bridge response must be an object")
        if response.get("id") != request_id:
            raise JcrMmr002BridgeError("PROTOCOL_ERROR", "bridge response id mismatch")
        error = response.get("error")
        if error:
            data = error.get("data") if isinstance(error, dict) else None
            code = data.get("code", "INTERNAL") if isinstance(data, dict) else "INTERNAL"
            message = error.get("message", "bridge error") if isinstance(error, dict) else str(error)
            raise JcrMmr002BridgeError(str(code), str(message))
        result = response.get("result")
        if not isinstance(result, dict):
            raise JcrMmr002BridgeError("PROTOCOL_ERROR", "bridge result must be an object")
        return result

    def _read_line(self) -> str:
        assert self._socket is not None
        chunks = bytearray()
        while True:
            chunk = self._socket.recv(4096)
            if not chunk:
                raise JcrMmr002BridgeError("DISCONNECTED", "bridge closed the connection")
            chunks.extend(chunk)
            if len(chunks) > self.max_line_bytes:
                raise JcrMmr002BridgeError("PROTOCOL_ERROR", "bridge response line is too long")
            newline = chunks.find(b"\n")
            if newline >= 0:
                return chunks[:newline].decode("utf-8")


__all__ = ["JcrMmr002BridgeClient", "JcrMmr002BridgeError", "SCHEMA_VERSION"]
