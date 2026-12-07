"""Recording session gate: identity, unacked blocking, off mode, fail-closed buffer.

Each test pins one of the four rules adopted from the ERCS JCR-MMR-002 event stream. The
point of the gate is that a short or interrupted episode can never look
complete, so the negative cases matter more than the happy path.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from jcheng_learning.native.session import (
    BUFFER_FULL,
    CONSUMER_MISMATCH,
    CRASHED,
    EPISODE_ACTIVE,
    EPISODE_CRASHED,
    EPISODE_FAILED,
    EPISODE_UNACKED,
    FAILED,
    IDLE,
    INVALID_EPISODE,
    NO_ACTIVE_EPISODE,
    SEALED,
    STATE_FILE,
    STATE_SCHEMA,
    RecordingRefused,
    RecordingSession,
)


def _session(tmp_path: Path, **kwargs) -> RecordingSession:
    return RecordingSession(tmp_path, **kwargs)


# -- happy path -----------------------------------------------------------


def test_an_episode_is_identified_by_its_id_and_consumer(tmp_path):
    session = _session(tmp_path)
    assert session.state == IDLE
    session.begin("ep-001", "recorder-a")
    assert session.episode == ("ep-001", "recorder-a")
    session.append({"t": 0})
    session.append({"t": 1})
    sealed = session.finish()
    assert sealed.episode_id == "ep-001"
    assert sealed.consumer_token == "recorder-a"
    assert sealed.events == 2
    assert sealed.output is True
    assert session.state == SEALED
    session.ack("recorder-a")
    assert session.state == IDLE
    assert session.episode is None


def test_the_state_file_is_written_atomically_and_reloads(tmp_path):
    session = _session(tmp_path)
    session.begin("ep-001", "recorder-a")
    session.append({"t": 0})
    session.finish()
    state = json.loads((tmp_path / STATE_FILE).read_text(encoding="utf-8"))
    assert state["schema"] == STATE_SCHEMA
    assert state["state"] == SEALED
    assert state["episode_id"] == "ep-001"
    assert state["consumer_token"] == "recorder-a"


# -- rule 1: one episode at a time ---------------------------------------


def test_a_second_begin_while_recording_is_refused(tmp_path):
    session = _session(tmp_path)
    session.begin("ep-001", "recorder-a")
    with pytest.raises(RecordingRefused) as caught:
        session.begin("ep-002", "recorder-a")
    assert caught.value.reason == EPISODE_ACTIVE


def test_an_empty_or_oversized_episode_id_is_refused(tmp_path):
    session = _session(tmp_path)
    with pytest.raises(RecordingRefused) as caught:
        session.begin("", "recorder-a")
    assert caught.value.reason == INVALID_EPISODE
    with pytest.raises(RecordingRefused):
        session.begin("x" * 129, "recorder-a")
    assert session.state == IDLE


# -- rule 2: a sealed but unacked episode blocks the next one -------------


def test_an_unacked_episode_blocks_the_next_one(tmp_path):
    session = _session(tmp_path)
    session.begin("ep-001", "recorder-a")
    session.finish()
    with pytest.raises(RecordingRefused) as caught:
        session.begin("ep-002", "recorder-a")
    assert caught.value.reason == EPISODE_UNACKED


def test_only_the_opening_consumer_may_acknowledge(tmp_path):
    session = _session(tmp_path)
    session.begin("ep-001", "recorder-a")
    session.finish()
    with pytest.raises(RecordingRefused) as caught:
        session.ack("recorder-b")
    assert caught.value.reason == CONSUMER_MISMATCH
    assert session.state == SEALED
    session.ack("recorder-a")
    session.begin("ep-002", "recorder-a")  # now allowed
    assert session.episode == ("ep-002", "recorder-a")


def test_a_sealed_episode_survives_a_restart_so_the_ack_can_arrive_later(tmp_path):
    first = _session(tmp_path)
    first.begin("ep-001", "recorder-a")
    first.finish()
    second = _session(tmp_path)
    assert second.state == SEALED
    with pytest.raises(RecordingRefused) as caught:
        second.begin("ep-002", "recorder-a")
    assert caught.value.reason == EPISODE_UNACKED
    second.ack("recorder-a")
    assert second.state == IDLE


# -- rule 3: recording off runs the same state machine --------------------


def test_recording_off_writes_no_output_and_does_not_block(tmp_path):
    session = _session(tmp_path, enabled=False)
    session.begin("ep-001", "recorder-a")
    session.append({"t": 0})
    sealed = session.finish()
    assert sealed.output is False
    assert sealed.events == 1
    assert session.state == IDLE  # nothing for a consumer to confirm
    session.begin("ep-002", "recorder-a")  # the next episode is not blocked
    assert session.episode == ("ep-002", "recorder-a")


# -- rule 4: a full buffer fails closed ----------------------------------


def test_a_full_buffer_fails_the_episode_instead_of_truncating(tmp_path):
    session = _session(tmp_path, capacity=2)
    session.begin("ep-001", "recorder-a")
    session.append({"t": 0})
    session.append({"t": 1})
    with pytest.raises(RecordingRefused) as caught:
        session.append({"t": 2})
    assert caught.value.reason == BUFFER_FULL
    assert session.state == FAILED
    with pytest.raises(RecordingRefused) as caught:
        session.finish()
    assert caught.value.reason == NO_ACTIVE_EPISODE
    with pytest.raises(RecordingRefused) as caught:
        session.begin("ep-002", "recorder-a")
    assert caught.value.reason == EPISODE_FAILED
    session.abandon()
    assert session.state == IDLE
    session.begin("ep-002", "recorder-a")


def test_a_positive_capacity_is_required(tmp_path):
    with pytest.raises(RecordingRefused):
        RecordingSession(tmp_path, capacity=0)


# -- crash and corrupt state ---------------------------------------------


def test_an_interrupted_episode_is_reported_as_crashed_and_blocks(tmp_path):
    first = _session(tmp_path)
    first.begin("ep-001", "recorder-a")
    first.append({"t": 0})  # the process "dies" here, no finish()
    second = _session(tmp_path)
    assert second.state == CRASHED
    with pytest.raises(RecordingRefused) as caught:
        second.begin("ep-002", "recorder-a")
    assert caught.value.reason == EPISODE_CRASHED
    second.abandon()
    assert second.state == IDLE


def test_an_unreadable_state_file_fails_closed(tmp_path):
    (tmp_path / STATE_FILE).write_text("{not json", encoding="utf-8")
    session = _session(tmp_path)
    assert session.state == FAILED
    with pytest.raises(RecordingRefused) as caught:
        session.begin("ep-001", "recorder-a")
    assert caught.value.reason == EPISODE_FAILED
    session.abandon()
    assert session.state == IDLE


def test_an_unknown_state_is_not_guessed(tmp_path):
    (tmp_path / STATE_FILE).write_text(
        json.dumps({"schema": STATE_SCHEMA, "state": "paused"}), encoding="utf-8"
    )
    assert _session(tmp_path).state == FAILED


# -- ordering guard ------------------------------------------------------


def test_append_and_ack_need_the_right_state(tmp_path):
    session = _session(tmp_path)
    with pytest.raises(RecordingRefused) as caught:
        session.append({"t": 0})
    assert caught.value.reason == NO_ACTIVE_EPISODE
    with pytest.raises(RecordingRefused) as caught:
        session.ack("recorder-a")
    assert caught.value.reason == NO_ACTIVE_EPISODE
    session.begin("ep-001", "recorder-a")
    with pytest.raises(RecordingRefused) as caught:
        session.ack("recorder-a")  # nothing sealed yet
    assert caught.value.reason == NO_ACTIVE_EPISODE
    assert session.status()["state"] == "recording"
