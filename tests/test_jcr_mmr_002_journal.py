import json

import pytest

from jcheng_learning.lerobot.jcr_mmr_002_journal import (
    JcrMmr002EventJournal,
    JcrMmr002JournalError,
    JcrMmr002JsonLineTransport,
    record_episode,
)


class FakeTransport:
    def __init__(self, events, *, complete=True, ack_error=False):
        self.events = events
        self.pos = 0
        self.complete = complete
        self.ack_error = ack_error
        self.acks = []

    def read(self, episode_id, after_sequence, max_events):
        while self.pos < len(self.events) and self.events[self.pos][0] <= after_sequence:
            self.pos += 1
        batch = self.events[self.pos : self.pos + max_events]
        self.pos += len(batch)
        return {
            "episode_id": episode_id,
            "events": [
                {"sequence": sequence, "json": json.dumps(payload)}
                for sequence, payload in batch
            ],
            "last_sequence": max((sequence for sequence, _ in batch), default=after_sequence),
            "complete": self.complete and self.pos >= len(self.events),
            "state": "ACTIVE",
        }

    def ack(self, episode_id, sequence):
        if self.ack_error:
            raise RuntimeError("ack failed")
        self.acks.append((episode_id, sequence))


def event(sequence, payload):
    return {"sequence": sequence, "json": json.dumps(payload)}


def stream_events():
    return [
        (1, {"type": "episode_start", "task_name": "pick",
             "instruction": "pick the bottle", "timestamp_ns": 0, "sample_hz": 25}),
        (2, {"type": "robot_state", "timestamp_ns": 40_000_000}),
        (3, {"type": "episode_end", "timestamp_ns": 80_000_000, "success": True}),
    ]


def test_pump_appends_acks_and_manifest(tmp_path):
    journal = JcrMmr002EventJournal(tmp_path / "ep", "ep-1")
    transport = FakeTransport(stream_events())
    assert journal.pump(transport, max_batches=1, max_events=2) == 2
    assert transport.acks == [("ep-1", 2)]
    assert journal.pump(transport, max_batches=1, max_events=2) == 1
    assert transport.acks[-1] == ("ep-1", 3)
    assert journal.finish(transport) == tmp_path / "ep"
    manifest = json.loads((tmp_path / "ep" / "manifest.json").read_text())
    assert manifest["state"] == "COMPLETED"
    assert manifest["success"] is True
    assert manifest["task"]["name"] == "pick"
    assert manifest["last_written_sequence"] == 3
    assert manifest["last_acked_sequence"] == 3
    assert len(manifest["integrity"]["events_sha256"]) == 64
    lines = (tmp_path / "ep" / "events.jsonl").read_text().splitlines()
    assert len(lines) == 3
    assert [json.loads(line)["event_sequence_id"] for line in lines] == [1, 2, 3]


def test_duplicate_event_is_skipped(tmp_path):
    journal = JcrMmr002EventJournal(tmp_path / "ep", "ep-1")
    first = event(1, {"type": "episode_start", "timestamp_ns": 0})
    second = event(2, {"type": "robot_state", "timestamp_ns": 10})
    assert journal.append([first, second]) == 2
    assert journal.append([second]) == 0
    assert len((tmp_path / "ep" / "events.jsonl").read_text().splitlines()) == 2


def test_sequence_gap_is_rejected(tmp_path):
    journal = JcrMmr002EventJournal(tmp_path / "ep", "ep-1")
    journal.append([event(1, {"type": "episode_start", "timestamp_ns": 0})])
    with pytest.raises(JcrMmr002JournalError, match="sequence gap"):
        journal.append([event(3, {"type": "robot_state", "timestamp_ns": 10})])


def test_invalid_json_is_rejected(tmp_path):
    journal = JcrMmr002EventJournal(tmp_path / "ep", "ep-1")
    with pytest.raises(JcrMmr002JournalError, match="JSON"):
        journal.append([{"sequence": 1, "json": "not-json"}])


def test_tail_repair_and_resume(tmp_path):
    root = tmp_path / "ep"
    root.mkdir()
    (root / "events.jsonl").write_bytes(
        json.dumps({"type": "episode_start", "event_sequence_id": 1}).encode() + b"\n"
        + b'{"type": "robot_state", "event_seq'
    )
    journal = JcrMmr002EventJournal(root, "ep-1")
    assert journal._last_written == 1
    assert (root / "events.jsonl").read_bytes().endswith(b"\n")
    assert journal.append([event(2, {"type": "robot_state", "timestamp_ns": 1})]) == 1
    assert journal._last_written == 2


def test_ack_failure_keeps_pending_and_retries(tmp_path):
    journal = JcrMmr002EventJournal(tmp_path / "ep", "ep-1")
    journal.append([event(1, {"type": "episode_start", "timestamp_ns": 0}),
                    event(2, {"type": "robot_state", "timestamp_ns": 1})])
    with pytest.raises(RuntimeError, match="ack failed"):
        journal.ack(FakeTransport([], ack_error=True))
    state = json.loads((tmp_path / "ep" / "journal_state.json").read_text())
    assert state["last_acked_sequence"] == 0
    assert state["pending_ack_sequence"] == 2
    transport = FakeTransport([])
    assert journal.ack(transport) == 2
    assert transport.acks == [("ep-1", 2)]
    state = json.loads((tmp_path / "ep" / "journal_state.json").read_text())
    assert state["last_acked_sequence"] == 2
    assert state["pending_ack_sequence"] == 0


def test_finish_timeout_marks_incomplete(tmp_path):
    journal = JcrMmr002EventJournal(tmp_path / "ep", "ep-1")
    transport = FakeTransport(stream_events()[:1], complete=False)
    with pytest.raises(JcrMmr002JournalError, match="did not complete"):
        journal.finish(transport, timeout_s=0.01, poll_s=0.001)
    manifest = json.loads((tmp_path / "ep" / "manifest.json").read_text())
    assert manifest["state"] == "INCOMPLETE"
    assert manifest["complete"] is False


def test_state_episode_mismatch_is_rejected(tmp_path):
    JcrMmr002EventJournal(tmp_path / "ep", "ep-1")
    with pytest.raises(JcrMmr002JournalError, match="another episode"):
        JcrMmr002EventJournal(tmp_path / "ep", "ep-2")


def test_json_line_transport_adapter():
    calls = []

    class Client:
        def read(self, token, episode_id, after_sequence, max_events):
            calls.append(("read", token, episode_id, after_sequence, max_events))
            return {"episode_id": episode_id, "events": []}

        def ack(self, token, episode_id, sequence):
            calls.append(("ack", token, episode_id, sequence))

    transport = JcrMmr002JsonLineTransport(Client(), "token-1")
    transport.read("ep-1", 4, 8)
    transport.ack("ep-1", 5)
    assert calls == [
        ("read", "token-1", "ep-1", 4, 8),
        ("ack", "token-1", "ep-1", 5),
    ]


def test_record_episode_wraps_enable_disable(tmp_path):
    calls = []
    transport = FakeTransport(stream_events())
    out = record_episode(
        transport,
        tmp_path / "ep",
        "ep-1",
        enable=lambda: calls.append("enable"),
        disable=lambda: calls.append("disable"),
    )
    assert out == tmp_path / "ep"
    assert calls == ["enable", "disable"]
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["state"] == "COMPLETED"


def test_record_episode_timeout_still_disables(tmp_path):
    calls = []
    transport = FakeTransport(stream_events()[:1], complete=False)
    with pytest.raises(JcrMmr002JournalError, match="did not complete"):
        record_episode(
            transport,
            tmp_path / "ep",
            "ep-1",
            timeout_s=0.01,
            poll_s=0.001,
            enable=lambda: calls.append("enable"),
            disable=lambda: calls.append("disable"),
        )
    assert calls == ["enable", "disable"]
    manifest = json.loads((tmp_path / "ep" / "manifest.json").read_text())
    assert manifest["state"] == "INCOMPLETE"


def test_record_episode_enable_failure_skips_disable(tmp_path):
    calls = []
    with pytest.raises(RuntimeError, match="enable failed"):
        record_episode(
            FakeTransport(stream_events()),
            tmp_path / "ep",
            "ep-1",
            enable=lambda: (_ for _ in ()).throw(RuntimeError("enable failed")),
            disable=lambda: calls.append("disable"),
        )
    assert calls == []


def test_record_episode_runs_during_between_enable_and_finish(tmp_path):
    calls = []
    transport = FakeTransport(stream_events())

    def during():
        calls.append("during")
        assert not (tmp_path / "ep" / "manifest.json").exists()

    out = record_episode(
        transport,
        tmp_path / "ep",
        "ep-1",
        enable=lambda: calls.append("enable"),
        during=during,
        disable=lambda: calls.append("disable"),
    )
    assert calls == ["enable", "during", "disable"]
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["state"] == "COMPLETED"


def test_record_episode_during_failure_marks_incomplete_and_disables(tmp_path):
    calls = []
    with pytest.raises(RuntimeError, match="during failed"):
        record_episode(
            FakeTransport(stream_events()),
            tmp_path / "ep",
            "ep-1",
            enable=lambda: calls.append("enable"),
            during=lambda: (_ for _ in ()).throw(RuntimeError("during failed")),
            disable=lambda: calls.append("disable"),
        )
    assert calls == ["enable", "disable"]
    manifest = json.loads((tmp_path / "ep" / "manifest.json").read_text())
    assert manifest["state"] == "INCOMPLETE"
    assert "recording callback failed" in manifest["outcome"]
