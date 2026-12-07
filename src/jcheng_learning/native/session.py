"""Recording session gate for the native episode store.

This module adds the *permission to record* that the store itself never had: who
may open an episode, what blocks the next one, and what happens when the buffer
fills. It writes no dataset and changes no schema — a caller that owns a
``NativeWriter`` seals the episode after :meth:`RecordingSession.finish` returns.

The four rules, taken from the ERCS JCR-MMR-002 event stream (see the audit in
``3P1_renew/phase1-piperx-absorb`` and the research report
``20261203-ercs-jcr-mmr-002-event-stream.md``):

1. an episode is identified by ``(episode_id, consumer_token)``;
2. a sealed but unacknowledged episode blocks the next one;
3. recording off keeps the same state machine and writes no episode;
4. a full buffer fails closed: the session refuses more events and refuses to
   seal, so a short episode can never be mistaken for a complete one.

State lives in ``<root>/recording_state.json`` and is written atomically. On
load, a state left in ``recording`` means the previous process died mid-episode;
it is reported as ``crashed`` and blocks new episodes until an operator calls
:meth:`RecordingSession.abandon`. That is deliberate: automatic recovery would
have to invent events.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

STATE_FILE = "recording_state.json"
STATE_SCHEMA = "jcheng.recording-state.v1"
DEFAULT_CAPACITY = 4096

IDLE = "idle"
RECORDING = "recording"
SEALED = "sealed"          # sealed, waiting for the consumer ACK
CRASHED = "crashed"        # loaded as recording: the previous process died
FAILED = "failed"          # buffer overflowed; must be abandoned

# Stable refusal reasons. A runtime log may carry the code; tests assert on it.
EPISODE_ACTIVE = "episode_active"
EPISODE_UNACKED = "episode_unacked"
EPISODE_CRASHED = "episode_crashed"
EPISODE_FAILED = "episode_failed"
NO_ACTIVE_EPISODE = "no_active_episode"
BUFFER_FULL = "buffer_full"
CONSUMER_MISMATCH = "consumer_mismatch"
INVALID_EPISODE = "invalid_episode"
STATE_CORRUPT = "state_corrupt"


class RecordingRefused(RuntimeError):
    """The session refused an operation; ``reason`` is a stable code."""

    def __init__(self, reason: str, message: str):
        self.reason = reason
        super().__init__(f"{reason}: {message}")


@dataclass(frozen=True)
class SealedEpisode:
    """What a finished session hands to the writer (and to its consumer)."""

    episode_id: str
    consumer_token: str
    events: int
    output: bool  # False when recording was off: nothing was written


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _check_token(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise RecordingRefused(INVALID_EPISODE, f"{field} must be a non-empty string")
    text = value.strip()
    if len(text) > 128:
        raise RecordingRefused(INVALID_EPISODE, f"{field} is longer than 128 characters")
    return text


class RecordingSession:
    """One recording gate over a directory; exactly one episode at a time."""

    def __init__(
        self,
        root: str | Path,
        *,
        enabled: bool = True,
        capacity: int = DEFAULT_CAPACITY,
    ):
        if capacity < 1:
            raise RecordingRefused(BUFFER_FULL, "capacity must be positive")
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.enabled = bool(enabled)
        self.capacity = int(capacity)
        self._events: list[Any] = []
        self._episode_id: str | None = None
        self._consumer: str | None = None
        self._state = self._load()
        if self._state.get("state") == SEALED:
            # A sealed episode survives a restart: the ACK may arrive later.
            self._episode_id = self._state.get("episode_id")
            self._consumer = self._state.get("consumer_token")

    # -- state ---------------------------------------------------------

    @property
    def state(self) -> str:
        return self._state["state"]

    @property
    def episode(self) -> tuple[str, str] | None:
        if self._episode_id is None or self._consumer is None:
            return None
        return (self._episode_id, self._consumer)

    def _load(self) -> dict[str, Any]:
        path = self.root / STATE_FILE
        if not path.is_file():
            return {"schema": STATE_SCHEMA, "state": IDLE}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return {
                "schema": STATE_SCHEMA,
                "state": FAILED,
                "reason": STATE_CORRUPT,
                "detail": str(exc),
            }
        if not isinstance(data, dict) or data.get("schema") != STATE_SCHEMA:
            return {
                "schema": STATE_SCHEMA,
                "state": FAILED,
                "reason": STATE_CORRUPT,
                "detail": "unexpected state file schema",
            }
        state = data.get("state")
        if state not in (IDLE, RECORDING, SEALED, FAILED):
            return {
                "schema": STATE_SCHEMA,
                "state": FAILED,
                "reason": STATE_CORRUPT,
                "detail": f"unknown state {state!r}",
            }
        if state == RECORDING:
            # The process that owned this episode is gone: fail closed.
            data = dict(data)
            data["state"] = CRASHED
            data["crashed_at"] = _now()
        return data

    def _save(self) -> None:
        data = dict(self._state)
        if self._episode_id is not None:
            data["episode_id"] = self._episode_id
            data["consumer_token"] = self._consumer
        payload = json.dumps(data, indent=2, sort_keys=True) + "\n"
        handle = tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=self.root, prefix=".recording_state.", delete=False
        )
        try:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        finally:
            handle.close()
        os.replace(handle.name, self.root / STATE_FILE)

    # -- operations ----------------------------------------------------

    def begin(self, episode_id: str, consumer_token: str) -> None:
        """Open an episode, or refuse with a stable reason."""
        episode = _check_token(episode_id, "episode_id")
        consumer = _check_token(consumer_token, "consumer_token")

        if self.state == RECORDING:
            raise RecordingRefused(EPISODE_ACTIVE, f"{self.episode} is still recording")
        if self.state == CRASHED:
            raise RecordingRefused(
                EPISODE_CRASHED,
                "the previous episode was interrupted; call abandon() after deciding "
                "what happened to it",
            )
        if self.state == FAILED:
            raise RecordingRefused(
                EPISODE_FAILED, "the previous episode failed; call abandon() first"
            )
        if self.state == SEALED:
            raise RecordingRefused(
                EPISODE_UNACKED,
                f"episode {self._state.get('episode_id')!r} was sealed but not acknowledged",
            )

        self._episode_id = episode
        self._consumer = consumer
        self._events = []
        self._state = {
            "schema": STATE_SCHEMA,
            "state": RECORDING,
            "recording": self.enabled,
            "capacity": self.capacity,
            "opened_at": _now(),
        }
        self._save()

    def append(self, event: Any) -> None:
        """Buffer one event; a full buffer fails the episode closed."""
        if self.state != RECORDING:
            raise RecordingRefused(NO_ACTIVE_EPISODE, "append() needs an open episode")
        if len(self._events) >= self.capacity:
            self._state = dict(self._state)
            self._state.update(
                {
                    "state": FAILED,
                    "reason": BUFFER_FULL,
                    "failed_at": _now(),
                    "events": len(self._events),
                }
            )
            self._save()
            raise RecordingRefused(
                BUFFER_FULL,
                f"capacity {self.capacity} reached; the episode is failed, not truncated",
            )
        self._events.append(event)

    def finish(self) -> SealedEpisode:
        """Seal the episode and hand it to the consumer.

        With recording off the same state machine runs but no output is
        produced, and the episode is acknowledged immediately: there is nothing
        for a consumer to confirm.
        """
        if self.state != RECORDING:
            raise RecordingRefused(NO_ACTIVE_EPISODE, "finish() needs an open episode")
        assert self._episode_id is not None and self._consumer is not None
        sealed = SealedEpisode(
            episode_id=self._episode_id,
            consumer_token=self._consumer,
            events=len(self._events),
            output=self.enabled,
        )
        self._events = []
        if self.enabled:
            self._state = {
                "schema": STATE_SCHEMA,
                "state": SEALED,
                "recording": True,
                "capacity": self.capacity,
                "sealed_at": _now(),
            }
        else:
            self._state = {
                "schema": STATE_SCHEMA,
                "state": IDLE,
                "recording": False,
                "capacity": self.capacity,
                "last_sealed": _now(),
                "last_events": sealed.events,
            }
            self._episode_id = None
            self._consumer = None
        self._save()
        return sealed

    def ack(self, consumer_token: str) -> None:
        """Acknowledge the sealed episode; the token must match the opener."""
        token = _check_token(consumer_token, "consumer_token")
        if self.state != SEALED:
            raise RecordingRefused(NO_ACTIVE_EPISODE, "ack() needs a sealed episode")
        if token != self._consumer:
            raise RecordingRefused(
                CONSUMER_MISMATCH,
                "only the consumer that opened the episode may acknowledge it",
            )
        self._state = {
            "schema": STATE_SCHEMA,
            "state": IDLE,
            "recording": True,
            "capacity": self.capacity,
            "acked_at": _now(),
        }
        self._episode_id = None
        self._consumer = None
        self._save()

    def abandon(self) -> None:
        """Drop a crashed or failed episode and return to idle.

        This is the only way out of ``crashed``/``failed``: the decision is
        explicit because the events of the lost episode cannot be recovered by
        the session.
        """
        if self.state not in (CRASHED, FAILED):
            raise RecordingRefused(
                NO_ACTIVE_EPISODE, "abandon() applies to a crashed or failed episode"
            )
        self._state = {
            "schema": STATE_SCHEMA,
            "state": IDLE,
            "recording": self.enabled,
            "capacity": self.capacity,
            "abandoned_at": _now(),
        }
        self._episode_id = None
        self._consumer = None
        self._events = []
        self._save()

    def status(self) -> dict[str, Any]:
        """A read-only snapshot for logs and operator tooling."""

        return {
            "state": self.state,
            "enabled": self.enabled,
            "episode": self.episode,
            "events": len(self._events),
            "capacity": self.capacity,
            "detail": dict(self._state),
        }
