"""JCR-MMR-002 event-stream adapter: JSON-line bridge client (D15).

The JCR-MMR-002 Native API is C++; this module defines the Python-side transport seam
for a small bridge process that exposes the canonical event stream over a Unix
socket using newline-delimited JSON. The bridge is not implemented here and is
not wired to the robot.

Request (one JSON object per line, one connection per request)::

    {"schema": "jcheng.jcr-mmr-002_event_stream_request.v1", "op": "read",
     "token": "...", "episode_id": "...", "after_sequence": 0,
     "max_events": 128}

Response::

    {"schema": "jcheng.jcr-mmr-002_event_stream_response.v1", "ok": true,
     "episode_id": "...", "events": [{"sequence": 1, "json": "..."}], ...}

Errors use ``{"ok": false, "code": "...", "error": "..."}``. The client maps
socket/JSON failures to `EventStreamTransportError` and malformed payloads to
`EventStreamProtocolError`; it never guesses a cursor.
"""

from __future__ import annotations

import json
import socket
from pathlib import Path
from typing import Any, Mapping

from ..errors import EventStreamProtocolError, EventStreamTransportError

REQUEST_SCHEMA = "jcheng.jcr-mmr-002_event_stream_request.v1"
RESPONSE_SCHEMA = "jcheng.jcr-mmr-002_event_stream_response.v1"


class JcrMmr002JsonLineClient:
    """`EventStreamClient` implementation over a Unix JSON-line bridge."""

    def __init__(
        self,
        socket_path: str | Path,
        *,
        timeout_s: float = 2.0,
        max_line_bytes: int = 4 * 1024 * 1024,
    ) -> None:
        self.socket_path = str(socket_path)
        self.timeout_s = float(timeout_s)
        self.max_line_bytes = int(max_line_bytes)

    # -- EventStreamClient ---------------------------------------------
    def enable(self, token: str, max_events: int = 1024) -> None:
        self._call("enable", token=token, max_events=int(max_events))

    def disable(self, token: str) -> None:
        self._call("disable", token=token)

    def read(
        self, token: str, episode_id: str, after_sequence: int, max_events: int
    ) -> Mapping[str, Any]:
        response = self._call(
            "read",
            token=token,
            episode_id=episode_id,
            after_sequence=int(after_sequence),
            max_events=int(max_events),
        )
        events = response.get("events", [])
        if not isinstance(events, list):
            raise EventStreamProtocolError("bridge read.events is not a list")
        for event in events:
            if not isinstance(event, Mapping):
                raise EventStreamProtocolError("bridge read event is not an object")
            if "sequence" not in event or "json" not in event:
                raise EventStreamProtocolError("bridge read event lacks sequence/json")
        return response

    def ack(self, token: str, episode_id: str, sequence: int) -> None:
        self._call("ack", token=token, episode_id=episode_id, sequence=int(sequence))

    def status(self, token: str, episode_id: str) -> Mapping[str, Any]:
        return self._call("status", token=token, episode_id=episode_id)

    # -- transport -----------------------------------------------------
    def _call(self, op: str, **fields: Any) -> Mapping[str, Any]:
        request = {"schema": REQUEST_SCHEMA, "op": op, **fields}
        payload = (
            json.dumps(request, ensure_ascii=False, sort_keys=True).encode("utf-8")
            + b"\n"
        )
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
                sock.settimeout(self.timeout_s)
                sock.connect(self.socket_path)
                sock.sendall(payload)
                response = self._read_line(sock)
        except (OSError, TimeoutError) as exc:
            raise EventStreamTransportError(
                f"JCR-MMR-002 event bridge {self.socket_path!r} {op}: {exc}"
            ) from exc
        if not response:
            raise EventStreamTransportError(
                f"JCR-MMR-002 event bridge {op}: empty response"
            )
        try:
            decoded = json.loads(response)
        except ValueError as exc:
            raise EventStreamProtocolError(
                f"JCR-MMR-002 event bridge {op}: invalid JSON response"
            ) from exc
        if not isinstance(decoded, Mapping):
            raise EventStreamProtocolError(
                f"JCR-MMR-002 event bridge {op}: response is not an object"
            )
        if decoded.get("ok") is False:
            code = str(decoded.get("code", "ERROR"))
            detail = str(decoded.get("error", ""))
            raise EventStreamTransportError(
                f"JCR-MMR-002 event bridge {op} refused: {code}: {detail}"
            )
        return decoded

    def _read_line(self, sock: socket.socket) -> bytes:
        buffer = bytearray()
        while True:
            chunk = sock.recv(65536)
            if not chunk:
                break
            buffer.extend(chunk)
            if len(buffer) > self.max_line_bytes:
                raise EventStreamProtocolError(
                    "JCR-MMR-002 event bridge response exceeds max_line_bytes"
                )
            newline = buffer.find(b"\n")
            if newline >= 0:
                return bytes(buffer[:newline])
        return bytes(buffer)
