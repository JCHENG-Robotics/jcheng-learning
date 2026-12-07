"""JCR-MMR-002 JSON-line event-stream adapter tests (fake bridge, no robot)."""

from __future__ import annotations

import json
import socket
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable

import pytest

from jcheng_learning.errors import (
    EventStreamProtocolError,
    EventStreamTransportError,
)
from jcheng_learning.lerobot.event_stream import EventStreamRecorder
from jcheng_learning.lerobot.jcr_mmr_002_stream import JcrMmr002JsonLineClient

Handler = Callable[[dict[str, Any]], Any]


class FakeBridge:
    """One-request-per-connection Unix JSON-line bridge."""

    def __init__(self, path: Path, handler: Handler) -> None:
        self.path = path
        self.handler = handler
        self.requests: list[dict[str, Any]] = []
        self._stop = False
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._sock.bind(str(path))
        self._sock.listen(8)
        self._sock.settimeout(0.1)
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        while not self._stop:
            try:
                conn, _ = self._sock.accept()
            except (socket.timeout, OSError):
                continue
            with conn:
                conn.settimeout(2.0)
                data = b""
                try:
                    while b"\n" not in data:
                        chunk = conn.recv(4096)
                        if not chunk:
                            break
                        data += chunk
                    if not data:
                        continue
                    request = json.loads(data.split(b"\n", 1)[0])
                    self.requests.append(request)
                    response = self.handler(request)
                    if response is None:
                        continue
                    if isinstance(response, bytes):
                        conn.sendall(response)
                    else:
                        conn.sendall(
                            json.dumps(response, ensure_ascii=False).encode("utf-8")
                            + b"\n"
                        )
                except Exception:
                    continue

    def close(self) -> None:
        self._stop = True
        try:
            self._sock.close()
        except OSError:
            pass
        self._thread.join(timeout=2)


@contextmanager
def bridge(tmp_path: Path, handler: Handler):
    server = FakeBridge(tmp_path / "jcr-mmr-002.sock", handler)
    try:
        yield server
    finally:
        server.close()


def ok(**fields: Any) -> dict[str, Any]:
    return {"schema": "jcheng.jcr-mmr-002_event_stream_response.v1", "ok": True, **fields}


def test_enable_sends_request(tmp_path):
    with bridge(tmp_path, lambda req: ok()) as server:
        client = JcrMmr002JsonLineClient(tmp_path / "jcr-mmr-002.sock")
        client.enable("token-1", max_events=16)
    assert server.requests == [
        {
            "schema": "jcheng.jcr-mmr-002_event_stream_request.v1",
            "op": "enable",
            "token": "token-1",
            "max_events": 16,
        }
    ]


def test_read_returns_events(tmp_path):
    events = [{"sequence": 1, "json": '{"type":"episode_start"}'}]
    with bridge(tmp_path, lambda req: ok(episode_id="ep1", events=events)):
        client = JcrMmr002JsonLineClient(tmp_path / "jcr-mmr-002.sock")
        response = client.read("t", "ep1", 0, 8)
    assert response["episode_id"] == "ep1"
    assert response["events"] == events


def test_read_rejects_malformed_events(tmp_path):
    with bridge(tmp_path, lambda req: ok(episode_id="ep1", events="bad")):
        client = JcrMmr002JsonLineClient(tmp_path / "jcr-mmr-002.sock")
        with pytest.raises(EventStreamProtocolError):
            client.read("t", "ep1", 0, 8)


def test_ack_and_status(tmp_path):
    with bridge(tmp_path, lambda req: ok(acked_sequence=req.get("sequence", 4))) as server:
        client = JcrMmr002JsonLineClient(tmp_path / "jcr-mmr-002.sock")
        client.ack("t", "ep1", 4)
        status = client.status("t", "ep1")
    assert server.requests[0]["op"] == "ack"
    assert server.requests[0]["sequence"] == 4
    assert status["acked_sequence"] == 4


def test_bridge_error_maps_to_transport(tmp_path):
    def handler(req):
        return {"ok": False, "code": "NOT_READY", "error": "no episode"}

    with bridge(tmp_path, handler):
        client = JcrMmr002JsonLineClient(tmp_path / "jcr-mmr-002.sock")
        with pytest.raises(EventStreamTransportError, match="NOT_READY"):
            client.status("t", "ep1")


def test_malformed_json_maps_to_protocol(tmp_path):
    with bridge(tmp_path, lambda req: b"not-json\n"):
        client = JcrMmr002JsonLineClient(tmp_path / "jcr-mmr-002.sock")
        with pytest.raises(EventStreamProtocolError):
            client.status("t", "ep1")


def test_non_object_response_maps_to_protocol(tmp_path):
    with bridge(tmp_path, lambda req: b"[]\n"):
        client = JcrMmr002JsonLineClient(tmp_path / "jcr-mmr-002.sock")
        with pytest.raises(EventStreamProtocolError):
            client.status("t", "ep1")


def test_empty_response_maps_to_transport(tmp_path):
    with bridge(tmp_path, lambda req: b"\n"):
        client = JcrMmr002JsonLineClient(tmp_path / "jcr-mmr-002.sock")
        with pytest.raises(EventStreamTransportError):
            client.status("t", "ep1")


def test_missing_socket_maps_to_transport(tmp_path):
    client = JcrMmr002JsonLineClient(tmp_path / "missing.sock")
    with pytest.raises(EventStreamTransportError):
        client.enable("t")


def test_timeout_maps_to_transport(tmp_path):
    with bridge(tmp_path, lambda req: None):
        client = JcrMmr002JsonLineClient(tmp_path / "jcr-mmr-002.sock", timeout_s=0.15)
        with pytest.raises(EventStreamTransportError):
            client.status("t", "ep1")


class FakeEpisodeBridge:
    def __init__(self) -> None:
        self.events: dict[str, list[str]] = {}
        self.acked: dict[str, int] = {}

    def __call__(self, request: dict[str, Any]) -> dict[str, Any]:
        op = request["op"]
        episode = request.get("episode_id", "")
        if op in ("enable", "disable"):
            return ok()
        if op == "ack":
            self.acked[episode] = int(request["sequence"])
            return ok()
        if op == "read":
            after = int(request["after_sequence"])
            rows = self.events.get(episode, [])
            events = [
                {"sequence": index + 1, "json": value}
                for index, value in enumerate(rows)
                if index + 1 > after
            ][: int(request["max_events"])]
            return ok(
                episode_id=episode,
                state="COMPLETED",
                active=False,
                complete=True,
                first_sequence=1 if rows else 0,
                last_sequence=len(rows),
                acked_sequence=self.acked.get(episode, 0),
                events=events,
            )
        if op == "status":
            rows = self.events.get(episode, [])
            return ok(
                episode_id=episode,
                state="COMPLETED",
                active=False,
                complete=True,
                first_sequence=1 if rows else 0,
                last_sequence=len(rows),
                acked_sequence=self.acked.get(episode, 0),
            )
        return {"ok": False, "code": "BAD_OP", "error": op}


def test_recorder_round_trip(tmp_path):
    fake = FakeEpisodeBridge()
    fake.events["ep1"] = [
        '{"event_sequence_id":1,"type":"episode_start"}',
        '{"event_sequence_id":2,"type":"episode_end"}',
    ]
    with bridge(tmp_path, fake) as server:
        client = JcrMmr002JsonLineClient(tmp_path / "jcr-mmr-002.sock")
        rec = EventStreamRecorder(client, "token", tmp_path / "ep", episode_id="ep1")
        rec.enable()
        assert rec.pump() == 2
        manifest = rec.finish()
        rec.close()
    assert manifest is not None
    assert json.loads(Path(manifest).read_text())["event_count"] == 2
    assert fake.acked["ep1"] == 2
    assert (tmp_path / "ep" / "events.jsonl").read_text().count("\n") == 2
    assert any(request["op"] == "ack" and request["sequence"] == 2 for request in server.requests)
