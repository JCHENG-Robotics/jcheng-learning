"""D15 canonical event stream tests (mock transport, no JCR-MMR-002)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from jcheng_learning.errors import (
    EventStreamCursorError,
    EventStreamEpisodeMismatch,
    EventStreamProtocolError,
    EventStreamTransportError,
)
from jcheng_learning.lerobot.event_stream import (
    EventStreamRecorder,
    MANIFEST_SCHEMA,
    STATE_SCHEMA,
)


class FakeClient:
    """Minimal JCR-MMR-002 bridge mock: per-episode strict sequence, ACK cursor."""

    def __init__(self) -> None:
        self.episodes: dict[str, list[tuple[int, str]]] = {}
        self.acked: dict[str, int] = {}
        self.enabled: set[str] = set()
        self.complete: set[str] = set()
        self.fail_ack = False

    def publish(self, episode: str, event_json: str) -> int:
        events = self.episodes.setdefault(episode, [])
        sequence = (events[-1][0] if events else 0) + 1
        events.append((sequence, event_json))
        return sequence

    def publish_at(self, episode: str, sequence: int, event_json: str) -> None:
        self.episodes.setdefault(episode, []).append((sequence, event_json))

    def enable(self, token: str, max_events: int = 1024) -> None:
        self.enabled.add(token)

    def disable(self, token: str) -> None:
        self.enabled.discard(token)

    def read(
        self, token: str, episode_id: str, after_sequence: int, max_events: int
    ) -> dict[str, Any]:
        events = [
            {"sequence": seq, "json": js}
            for seq, js in self.episodes.get(episode_id, [])
            if seq > after_sequence
        ][:max_events]
        status = self.status(token, episode_id)
        status["events"] = events
        return status

    def ack(self, token: str, episode_id: str, sequence: int) -> None:
        if self.fail_ack:
            raise EventStreamTransportError("ack unavailable")
        last = max((s for s, _ in self.episodes.get(episode_id, [])), default=0)
        if sequence > last:
            raise EventStreamProtocolError(f"ack {sequence} beyond last {last}")
        if sequence < self.acked.get(episode_id, 0):
            raise EventStreamProtocolError("ack regression")
        self.acked[episode_id] = sequence

    def status(self, token: str, episode_id: str) -> dict[str, Any]:
        events = self.episodes.get(episode_id, [])
        return {
            "schema": "ercs.jcr-mmr-002.event_stream.v1",
            "episode_id": episode_id,
            "state": "COMPLETED" if episode_id in self.complete else "RECORDING",
            "active": episode_id not in self.complete,
            "complete": episode_id in self.complete,
            "first_sequence": 1 if events else 0,
            "last_sequence": max((s for s, _ in events), default=0),
            "acked_sequence": self.acked.get(episode_id, 0),
        }


@pytest.fixture()
def episode() -> str:
    return "s1-run_ep1"


@pytest.fixture()
def client() -> FakeClient:
    return FakeClient()


def recorder(client: FakeClient, root: Path, episode: str, **kwargs: Any) -> EventStreamRecorder:
    return EventStreamRecorder(
        client=client,
        token="consumer-1",
        root=root,
        episode_id=episode,
        **kwargs,
    )


def test_pump_persists_and_acks_in_order(tmp_path, client, episode):
    for i in range(1, 4):
        client.publish(episode, f'{{"event_sequence_id":{i}}}')
    rec = recorder(client, tmp_path, episode)
    rec.enable()
    assert rec.pump() == 3
    state = rec.state()
    assert state["last_written_sequence"] == 3
    assert state["last_acked_sequence"] == 3
    assert state["pending_ack_sequence"] == 0
    lines = (tmp_path / "events.jsonl").read_text().splitlines()
    assert len(lines) == 3
    assert json.loads(lines[0])["sequence"] == 1
    assert client.acked[episode] == 3


def test_identical_duplicate_is_idempotent(tmp_path, client, episode):
    rec = recorder(client, tmp_path, episode)
    assert rec.append(1, '{"event_sequence_id":1}') is True
    assert rec.append(1, '{"event_sequence_id":1}') is False
    assert rec.state()["last_written_sequence"] == 1
    assert len((tmp_path / "events.jsonl").read_text().splitlines()) == 1


def test_conflicting_duplicate_is_rejected(tmp_path, client, episode):
    rec = recorder(client, tmp_path, episode)
    rec.append(1, '{"event_sequence_id":1,"type":"a"}')
    with pytest.raises(EventStreamProtocolError):
        rec.append(1, '{"event_sequence_id":1,"type":"b"}')


def test_sequence_gap_is_rejected(tmp_path, client, episode):
    client.publish_at(episode, 1, '{"event_sequence_id":1}')
    client.publish_at(episode, 3, '{"event_sequence_id":3}')
    with pytest.raises(EventStreamProtocolError):
        recorder(client, tmp_path, episode).pump()


def test_partial_tail_is_repaired(tmp_path, client, episode):
    client.publish(episode, '{"event_sequence_id":1}')
    client.publish(episode, '{"event_sequence_id":2}')
    rec = recorder(client, tmp_path, episode)
    rec.append(1, '{"event_sequence_id":1}')
    rec.append(2, '{"event_sequence_id":2}')
    with open(tmp_path / "events.jsonl", "ab") as handle:
        handle.write(b'{"sequence":3')
    recovered = recorder(client, tmp_path, episode)
    assert recovered.state()["last_written_sequence"] == 2
    assert len((tmp_path / "events.jsonl").read_text().splitlines()) == 2


def test_crash_after_append_before_state_reacks(tmp_path, client, episode):
    client.publish(episode, '{"event_sequence_id":1}')
    client.publish(episode, '{"event_sequence_id":2}')
    rec = recorder(client, tmp_path, episode)
    rec.append(1, '{"event_sequence_id":1}')
    rec.append(2, '{"event_sequence_id":2}')
    recovered = recorder(client, tmp_path, episode)
    state = recovered.state()
    assert state["last_written_sequence"] == 2
    assert state["last_acked_sequence"] == 2
    assert client.acked[episode] == 2


def test_crash_after_pending_before_ack_retries(tmp_path, client, episode):
    client.publish(episode, '{"event_sequence_id":1}')
    client.publish(episode, '{"event_sequence_id":2}')
    client.fail_ack = True
    rec = recorder(client, tmp_path, episode)
    with pytest.raises(EventStreamTransportError):
        rec.pump()
    assert rec.state()["pending_ack_sequence"] == 2
    client.fail_ack = False
    recovered = recorder(client, tmp_path, episode)
    assert recovered.state()["last_acked_sequence"] == 2
    assert recovered.state()["pending_ack_sequence"] == 0


def test_remote_ack_ahead_is_reconciled(tmp_path, client, episode):
    client.publish(episode, '{"event_sequence_id":1}')
    client.publish(episode, '{"event_sequence_id":2}')
    client.fail_ack = True
    with pytest.raises(EventStreamTransportError):
        recorder(client, tmp_path, episode).pump()
    client.acked[episode] = 2
    state = recorder(client, tmp_path, episode).state()
    assert state["last_acked_sequence"] == 2
    assert state["pending_ack_sequence"] == 0


def test_remote_ack_regression_is_rejected(tmp_path, client, episode):
    client.publish(episode, '{"event_sequence_id":1}')
    client.publish(episode, '{"event_sequence_id":2}')
    recorder(client, tmp_path, episode).pump()
    client.acked[episode] = 1
    with pytest.raises(EventStreamCursorError):
        recorder(client, tmp_path, episode)


def test_state_ahead_of_journal_is_rejected(tmp_path, client, episode):
    recorder(client, tmp_path, episode).append(1, '{"event_sequence_id":1}')
    state = {
        "schema": STATE_SCHEMA,
        "episode_id": episode,
        "last_written_sequence": 5,
        "last_acked_sequence": 0,
        "pending_ack_sequence": 0,
    }
    (tmp_path / "stream_state.json").write_text(json.dumps(state))
    with pytest.raises(EventStreamCursorError):
        recorder(client, tmp_path, episode)


def test_episode_mismatch_is_rejected(tmp_path, client, episode):
    rec = recorder(client, tmp_path, episode)
    with pytest.raises(EventStreamEpisodeMismatch):
        rec.bind("another-episode")


def test_dataset_off_has_no_manifest(tmp_path, client, episode):
    client.publish(episode, '{"event_sequence_id":1}')
    client.publish(episode, '{"event_sequence_id":2}')
    client.complete.add(episode)
    rec = recorder(client, tmp_path, episode, journal_only=True)
    assert rec.finish() is None
    assert (tmp_path / "events.jsonl").exists()
    assert not (tmp_path / "manifest.json").exists()


def test_finish_drains_and_writes_manifest(tmp_path, client, episode):
    for i in range(1, 6):
        client.publish(episode, f'{{"event_sequence_id":{i}}}')
    client.complete.add(episode)
    rec = recorder(client, tmp_path, episode, max_batch=2)
    manifest_path = rec.finish()
    assert manifest_path is not None
    manifest = json.loads(Path(manifest_path).read_text())
    assert manifest["schema"] == MANIFEST_SCHEMA
    assert manifest["event_count"] == 5
    assert manifest["last_sequence"] == 5
    assert manifest["episode_id"] == episode
    assert rec.state()["last_acked_sequence"] == 5


def test_pump_is_idempotent(tmp_path, client, episode):
    client.publish(episode, '{"event_sequence_id":1}')
    rec = recorder(client, tmp_path, episode)
    assert rec.pump() == 1
    assert rec.pump() == 0
    assert len((tmp_path / "events.jsonl").read_text().splitlines()) == 1
