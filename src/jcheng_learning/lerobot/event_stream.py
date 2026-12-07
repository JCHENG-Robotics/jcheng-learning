"""ROS-free canonical episode event stream consumer (D15).

Ports the ERCS S1/S2 contract into ``jcheng-learning`` as a transport-neutral
consumer: strict +1 sequences, idempotent duplicate publish, fsync before ACK,
atomic pending/confirmed state, partial-tail repair, crash recovery and a
remote-ACK reconciliation rule. Dataset-OFF records the journal only.

The transport seam is ``EventStreamClient``; JCR-MMR-002 Native IPC is not implemented
here and this module carries no motion authority. Provenance: A16 D15 /
``ERCS/jcr-mmr-002-control-r366-sdk`` S1/S2; MVE ``phase1-d15`` (14 tests).
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Protocol

from ..errors import (
    EventStreamCursorError,
    EventStreamEpisodeMismatch,
    EventStreamProtocolError,
    EventStreamTransportError,
)


STATE_SCHEMA = "jcheng.event_stream_state.v1"
MANIFEST_SCHEMA = "jcheng.event_stream_manifest.v1"
JOURNAL_NAME = "events.jsonl"
STATE_NAME = "stream_state.json"
MANIFEST_NAME = "manifest.json"


@dataclass(frozen=True)
class EventEnvelope:
    sequence: int
    json: str

    def payload(self) -> Any:
        return json.loads(self.json)


class EventStreamClient(Protocol):
    """Transport seam implemented by the JCR-MMR-002 bridge (or a mock)."""

    def enable(self, token: str, max_events: int = 1024) -> None: ...

    def disable(self, token: str) -> None: ...

    def read(
        self, token: str, episode_id: str, after_sequence: int, max_events: int
    ) -> Mapping[str, Any]: ...

    def ack(self, token: str, episode_id: str, sequence: int) -> None: ...

    def status(self, token: str, episode_id: str) -> Mapping[str, Any]: ...


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
        dir_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _json_bytes(value: Mapping[str, Any]) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")


class EventStreamRecorder:
    """Durable consumer for one episode's canonical event stream."""

    def __init__(
        self,
        client: EventStreamClient,
        token: str,
        root: str | Path,
        *,
        episode_id: str | None = None,
        journal_only: bool = False,
        max_batch: int = 128,
        fsync: bool = True,
    ) -> None:
        self.client = client
        self.token = token
        self.root = Path(root)
        self.episode_id = episode_id
        self.journal_only = bool(journal_only)
        self.max_batch = max(1, int(max_batch))
        self.fsync = bool(fsync)
        self.root.mkdir(parents=True, exist_ok=True)
        self._journal: dict[int, str] = {}
        self._last_written = 0
        self._last_acked = 0
        self._pending = 0
        self._enabled = False
        if episode_id is not None:
            self.recover()

    # -- paths ---------------------------------------------------------
    @property
    def journal_path(self) -> Path:
        return self.root / JOURNAL_NAME

    @property
    def state_path(self) -> Path:
        return self.root / STATE_NAME

    @property
    def manifest_path(self) -> Path:
        return self.root / MANIFEST_NAME

    # -- lifecycle -----------------------------------------------------
    def enable(self, max_events: int = 1024) -> None:
        self.client.enable(self.token, max_events=max_events)
        self._enabled = True

    def bind(self, episode_id: str) -> Mapping[str, Any]:
        if self.episode_id is not None and self.episode_id != episode_id:
            raise EventStreamEpisodeMismatch(
                f"recorder already bound to {self.episode_id!r}, not {episode_id!r}"
            )
        self.episode_id = episode_id
        return self.recover()

    def close(self) -> None:
        try:
            self.ack_pending()
        finally:
            if self._enabled:
                self.client.disable(self.token)
                self._enabled = False

    # -- journal -------------------------------------------------------
    def _repair_journal(self) -> None:
        path = self.journal_path
        if not path.exists():
            return
        data = path.read_bytes()
        if not data:
            return
        changed = False
        if not data.endswith(b"\n"):
            cut = data.rfind(b"\n")
            data = data[: cut + 1] if cut >= 0 else b""
            changed = True
        if changed:
            path.write_bytes(data)
        journal: dict[int, str] = {}
        expected = 1
        for line in data.splitlines():
            if not line:
                continue
            try:
                row = json.loads(line)
                sequence = int(row["sequence"])
                event_json = row["json"]
            except (ValueError, KeyError, TypeError) as exc:
                raise EventStreamProtocolError(f"invalid journal line: {line[:120]!r}") from exc
            if not isinstance(event_json, str):
                raise EventStreamProtocolError(f"sequence {sequence}: json field is not a string")
            if sequence != expected:
                raise EventStreamProtocolError(
                    f"journal sequence {sequence} does not follow {expected - 1}"
                )
            journal[sequence] = event_json
            expected += 1
        self._journal = journal
        self._last_written = expected - 1

    def _load_state(self) -> Mapping[str, Any] | None:
        if not self.state_path.exists():
            return None
        try:
            state = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise EventStreamCursorError(f"unreadable stream state: {exc}") from exc
        if state.get("schema") != STATE_SCHEMA:
            raise EventStreamCursorError(f"unexpected state schema {state.get('schema')!r}")
        return state

    def _write_state(self) -> None:
        state = {
            "schema": STATE_SCHEMA,
            "episode_id": self.episode_id,
            "last_written_sequence": self._last_written,
            "last_acked_sequence": self._last_acked,
            "pending_ack_sequence": self._pending,
        }
        _atomic_write(self.state_path, _json_bytes(state))

    # -- recovery ------------------------------------------------------
    def recover(self) -> Mapping[str, Any]:
        """Rebuild local state and reconcile with the remote cursor."""
        if self.episode_id is None:
            raise EventStreamEpisodeMismatch("episode_id is not bound")
        self._repair_journal()
        state = self._load_state()
        if state is None:
            # A journal without state means the crash happened after an fsynced
            # append but before the pending-state write. Every durable event is
            # safe to ACK, so recover with pending = last_written.
            self._last_acked = 0
            self._pending = self._last_written
            self._write_state()
        else:
            if state.get("episode_id") != self.episode_id:
                raise EventStreamEpisodeMismatch(
                    f"state belongs to {state.get('episode_id')!r}, "
                    f"not {self.episode_id!r}"
                )
            last_written = int(state.get("last_written_sequence", 0))
            last_acked = int(state.get("last_acked_sequence", 0))
            pending = int(state.get("pending_ack_sequence", 0))
            if last_written > self._last_written:
                raise EventStreamCursorError(
                    f"state last_written={last_written} exceeds journal "
                    f"{self._last_written}"
                )
            if last_acked > last_written or pending > last_written:
                raise EventStreamCursorError(
                    f"state cursors exceed last_written={last_written}"
                )
            self._last_acked = last_acked
            self._pending = pending

        remote = self.client.status(self.token, self.episode_id)
        remote_episode = remote.get("episode_id")
        if remote_episode is not None and remote_episode != self.episode_id:
            raise EventStreamEpisodeMismatch(
                f"remote episode {remote_episode!r} != {self.episode_id!r}"
            )
        remote_acked = int(remote.get("acked_sequence", 0))
        if remote_acked > self._last_written:
            raise EventStreamCursorError(
                f"remote ack {remote_acked} exceeds local journal "
                f"{self._last_written}"
            )
        if remote_acked < self._last_acked:
            raise EventStreamCursorError(
                f"remote ack {remote_acked} regressed below local "
                f"{self._last_acked}"
            )
        if remote_acked > self._last_acked:
            # The remote ACK is ahead of local state. The journal is fsynced,
            # so the safe recovery is to accept the remote cursor.
            self._last_acked = remote_acked
            self._pending = 0
        if remote_acked < self._last_written and self._pending < self._last_written:
            # Journal entries beyond the durable ACK are fsynced but unacked.
            # Re-ACK the durable cursor; a crash before the pending-state write
            # has no other record of them.
            self._pending = self._last_written
        if self._pending < self._last_acked:
            self._pending = 0
        self._write_state()
        if self._pending > self._last_acked:
            self.ack_pending()
        return self.state()

    # -- append --------------------------------------------------------
    def append(self, sequence: int, event_json: str) -> bool:
        """Append one event. Returns False for an identical duplicate."""
        if self.episode_id is None:
            raise EventStreamEpisodeMismatch("episode_id is not bound")
        if not isinstance(event_json, str):
            raise EventStreamProtocolError("event_json must be the original JSON string")
        sequence = int(sequence)
        if sequence < 1:
            raise EventStreamProtocolError(f"sequence must be >= 1, got {sequence}")
        if sequence <= self._last_written:
            if self._journal.get(sequence) == event_json:
                return False
            raise EventStreamProtocolError(
                f"sequence {sequence} was already written with different content"
            )
        if sequence != self._last_written + 1:
            raise EventStreamProtocolError(
                f"sequence gap: expected {self._last_written + 1}, got {sequence}"
            )
        line = _json_bytes({"sequence": sequence, "json": event_json})
        with open(self.journal_path, "ab") as handle:
            handle.write(line)
            handle.flush()
            if self.fsync:
                os.fsync(handle.fileno())
        self._journal[sequence] = event_json
        self._last_written = sequence
        return True

    # -- pump / ack ----------------------------------------------------
    def pump(self) -> int:
        """Read new events, persist them, then ACK the durable cursor."""
        if self.episode_id is None:
            raise EventStreamEpisodeMismatch("episode_id is not bound")
        after = max(self._last_written, self._last_acked)
        response = self.client.read(
            self.token, self.episode_id, after, self.max_batch
        )
        remote_episode = response.get("episode_id")
        if remote_episode is not None and remote_episode != self.episode_id:
            raise EventStreamEpisodeMismatch(
                f"read returned episode {remote_episode!r}, "
                f"expected {self.episode_id!r}"
            )
        events = response.get("events") or []
        appended = 0
        for event in events:
            if not isinstance(event, Mapping):
                raise EventStreamProtocolError("transport event is not an object")
            try:
                sequence = int(event["sequence"])
                event_json = event["json"]
            except (KeyError, TypeError, ValueError) as exc:
                raise EventStreamProtocolError(f"malformed transport event: {event!r}") from exc
            if not isinstance(event_json, str):
                raise EventStreamProtocolError("transport event json is not a string")
            if self.append(sequence, event_json):
                appended += 1
        if events:
            self._pending = self._last_written
            self._write_state()
            self.ack_pending()
        return appended

    def ack_pending(self) -> bool:
        if self._pending <= self._last_acked:
            self._pending = 0
            return False
        target = self._pending
        self.client.ack(self.token, self.episode_id, target)
        self._last_acked = target
        self._pending = 0
        self._write_state()
        return True

    def finish(self, max_pumps: int = 10000) -> Path | None:
        """Drain the episode, ACK, and write the manifest (Dataset-ON)."""
        if self.episode_id is None:
            raise EventStreamEpisodeMismatch("episode_id is not bound")
        for _ in range(max_pumps):
            self.pump()
            status = self.client.status(self.token, self.episode_id)
            complete = bool(status.get("complete"))
            last_sequence = int(status.get("last_sequence", 0))
            if complete and last_sequence <= self._last_written:
                break
        else:
            raise EventStreamProtocolError("episode did not drain within max_pumps")
        self.ack_pending()
        if self.journal_only:
            return None
        journal = self.journal_path.read_bytes()
        manifest = {
            "schema": MANIFEST_SCHEMA,
            "episode_id": self.episode_id,
            "first_sequence": 1 if self._last_written else 0,
            "last_sequence": self._last_written,
            "event_count": len(self._journal),
            "journal_sha256": hashlib.sha256(journal).hexdigest(),
            "journal_only": False,
        }
        _atomic_write(self.manifest_path, _json_bytes(manifest))
        return self.manifest_path

    # -- observability -------------------------------------------------
    def state(self) -> Mapping[str, Any]:
        return {
            "schema": STATE_SCHEMA,
            "episode_id": self.episode_id,
            "last_written_sequence": self._last_written,
            "last_acked_sequence": self._last_acked,
            "pending_ack_sequence": self._pending,
        }
