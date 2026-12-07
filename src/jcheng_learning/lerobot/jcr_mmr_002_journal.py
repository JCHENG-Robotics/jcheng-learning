"""Durable JcrMmr002 event journal with replay-safe append and ACK ordering.

The ecosystem's ``JcrMmr002JsonLineClient`` is a transport; the recording state
machine lives elsewhere. B3 ``lerobot-jcr_mmr_002`` adds an append-only journal that

- validates contiguous event sequences and JSON payloads;
- writes each batch to ``events.jsonl`` and fsyncs before ACK;
- persists ``last_written``/``last_acked``/``pending_ack`` in a state file;
- repairs a partial trailing line after a crash;
- writes a COMPLETE/INCOMPLETE manifest with the events SHA-256.

This module is transport-agnostic: a caller supplies ``read``/``ack``. It does
not open a socket, own a recording session or fetch media.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol


class JcrMmr002JournalError(RuntimeError):
    """The journal is corrupt, the sequence is broken or the stream timed out."""


class EventTransport(Protocol):
    def read(
        self, episode_id: str, after_sequence: int, max_events: int
    ) -> Mapping[str, Any]: ...

    def ack(self, episode_id: str, sequence: int) -> None: ...


class JcrMmr002JsonLineTransport:
    """Adapt ``JcrMmr002JsonLineClient`` (token-based) to :class:`EventTransport`."""

    def __init__(self, client: Any, token: str) -> None:
        self.client = client
        self.token = str(token)

    def read(
        self, episode_id: str, after_sequence: int, max_events: int
    ) -> Mapping[str, Any]:
        return self.client.read(self.token, episode_id, after_sequence, max_events)

    def ack(self, episode_id: str, sequence: int) -> None:
        self.client.ack(self.token, episode_id, sequence)


class JcrMmr002EventJournal:
    STATE_SCHEMA = "jcheng.jcr_mmr_002.event_journal_state.v1"
    MANIFEST_SCHEMA = "jcheng.jcr_mmr_002.event_journal.v1"

    def __init__(self, directory: str | Path, episode_id: str) -> None:
        if not str(episode_id):
            raise ValueError("episode_id is required")
        self.directory = Path(directory)
        self.episode_id = str(episode_id)
        self.events_path = self.directory / "events.jsonl"
        self.state_path = self.directory / "journal_state.json"
        self.manifest_path = self.directory / "manifest.json"
        self.directory.mkdir(parents=True, exist_ok=True)
        self._repair_tail()
        self._last_written, self._start, self._end = self._scan_log()
        self._last_acked = 0
        self._pending_ack = 0
        self._last_seen = 0
        self._complete = False
        self._batch_state = ""
        self._load_state()
        self._write_state()

    # ---------------------------------------------------------------- state
    def _atomic_write(self, path: Path, text: str) -> None:
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)

    def _write_state(self) -> None:
        self._atomic_write(
            self.state_path,
            json.dumps(
                {
                    "schema": self.STATE_SCHEMA,
                    "episode_id": self.episode_id,
                    "last_written_sequence": self._last_written,
                    "last_acked_sequence": self._last_acked,
                    "pending_ack_sequence": self._pending_ack,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
        )

    def _load_state(self) -> None:
        self.state_path.with_name(self.state_path.name + ".tmp").unlink(missing_ok=True)
        if not self.state_path.is_file():
            return
        try:
            state = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise JcrMmr002JournalError("event journal state is corrupt") from exc
        if not isinstance(state, dict):
            raise JcrMmr002JournalError("event journal state must be an object")
        if str(state.get("episode_id", "")) != self.episode_id:
            raise JcrMmr002JournalError("event journal belongs to another episode")
        written = int(state.get("last_written_sequence", 0))
        acked = int(state.get("last_acked_sequence", 0))
        pending = int(state.get("pending_ack_sequence", 0))
        if written > self._last_written:
            written = self._last_written
        if acked > written:
            acked = written
        if pending > written:
            pending = 0
        self._last_written = written
        self._last_acked = acked
        self._pending_ack = pending
        self._write_state()

    # ---------------------------------------------------------------- log
    def _repair_tail(self) -> None:
        if not self.events_path.is_file():
            return
        data = self.events_path.read_bytes()
        if not data or data.endswith(b"\n"):
            return
        cut = data.rfind(b"\n") + 1
        with self.events_path.open("r+b") as handle:
            handle.truncate(cut)
            handle.flush()
            os.fsync(handle.fileno())

    def _scan_log(self) -> tuple[int, dict[str, Any] | None, dict[str, Any] | None]:
        if not self.events_path.is_file():
            return 0, None, None
        last = 0
        start = end = None
        for line in self.events_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise JcrMmr002JournalError("existing JcrMmr002 event log is corrupt") from exc
            if not isinstance(payload, dict):
                raise JcrMmr002JournalError("existing JcrMmr002 event log is corrupt")
            try:
                sequence = int(payload.get("event_sequence_id", last + 1))
            except (TypeError, ValueError) as exc:
                raise JcrMmr002JournalError("existing JcrMmr002 event log has invalid sequence") from exc
            if sequence != last + 1:
                raise JcrMmr002JournalError(
                    f"existing JcrMmr002 event log sequence gap: expected {last + 1}, got {sequence}"
                )
            last = sequence
            if payload.get("type") == "episode_start":
                start = payload
            elif payload.get("type") in ("episode_end", "episode_abort"):
                end = payload
        return last, start, end

    @staticmethod
    def _payload(event: Any) -> dict[str, Any]:
        if not isinstance(event, dict):
            raise JcrMmr002JournalError("JcrMmr002 event entry is not an object")
        raw = event.get("json")
        if not isinstance(raw, str):
            raise JcrMmr002JournalError("JcrMmr002 event has no JSON payload")
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise JcrMmr002JournalError("JcrMmr002 event payload is not valid JSON") from exc
        if not isinstance(payload, dict):
            raise JcrMmr002JournalError("JcrMmr002 event payload is not an object")
        return payload

    def _observe(self, payload: dict[str, Any]) -> None:
        kind = payload.get("type")
        if kind == "episode_start":
            self._start = payload
        elif kind in ("episode_end", "episode_abort"):
            self._end = payload

    def append(self, events: list[Any]) -> int:
        """Append a contiguous batch, fsync it and update the state file."""
        if not events:
            return 0
        appended = 0
        with self.events_path.open("ab") as handle:
            for event in events:
                payload = self._payload(event)
                try:
                    sequence = int(event.get("sequence", 0))
                except (TypeError, ValueError) as exc:
                    raise JcrMmr002JournalError("JcrMmr002 event has an invalid sequence") from exc
                if sequence <= 0:
                    raise JcrMmr002JournalError("JcrMmr002 event sequence must be positive")
                if sequence <= self._last_written:
                    continue
                if sequence != self._last_written + 1:
                    raise JcrMmr002JournalError(
                        f"JcrMmr002 event sequence gap: wrote {self._last_written}, got {sequence}"
                    )
                existing = payload.get("event_sequence_id")
                if existing is None:
                    payload["event_sequence_id"] = sequence
                else:
                    try:
                        existing_sequence = int(existing)
                    except (TypeError, ValueError) as exc:
                        raise JcrMmr002JournalError(
                            f"JcrMmr002 event payload has invalid sequence {existing!r}"
                        ) from exc
                    if existing_sequence != sequence:
                        raise JcrMmr002JournalError(
                            f"JcrMmr002 event payload sequence {existing_sequence} "
                            f"does not match batch sequence {sequence}"
                        )
                handle.write(
                    json.dumps(payload, separators=(",", ":")).encode("utf-8") + b"\n"
                )
                self._last_written = sequence
                self._observe(payload)
                appended += 1
            handle.flush()
            os.fsync(handle.fileno())
        if appended:
            self._write_state()
        return appended

    # ---------------------------------------------------------------- ack
    def ack(self, transport: EventTransport, sequence: int | None = None) -> int:
        """Persist pending ACK, call the transport, then clear pending."""
        target = self._last_written if sequence is None else int(sequence)
        if target <= self._last_acked:
            return self._last_acked
        if target > self._last_written:
            raise JcrMmr002JournalError("cannot ACK events that were not durably written")
        self._pending_ack = target
        self._write_state()
        transport.ack(self.episode_id, target)
        self._last_acked = target
        self._pending_ack = 0
        self._write_state()
        return target

    # ---------------------------------------------------------------- pump
    def pump(
        self,
        transport: EventTransport,
        *,
        max_batches: int = 1,
        max_events: int = 256,
    ) -> int:
        """Read, persist and ACK currently available events. Never sleeps."""
        appended = 0
        for _ in range(max(1, max_batches)):
            batch = transport.read(self.episode_id, self._last_written, max_events)
            if not isinstance(batch, Mapping):
                raise JcrMmr002JournalError("JcrMmr002 event batch is not an object")
            if str(batch.get("episode_id", "")) != self.episode_id:
                raise JcrMmr002JournalError("JcrMmr002 event batch Episode identity mismatch")
            events = batch.get("events") or []
            if not isinstance(events, list):
                raise JcrMmr002JournalError("JcrMmr002 event batch has no event list")
            appended += self.append(events)
            self._last_seen = max(
                self._last_seen, int(batch.get("last_sequence", 0))
            )
            if batch.get("state"):
                self._batch_state = str(batch["state"])
            if bool(batch.get("complete")):
                self._complete = True
            if self._last_written > self._last_acked:
                self.ack(transport)
            if not events:
                break
            if self._complete and self._last_written >= self._last_seen:
                break
        return appended

    def finish(
        self,
        transport: EventTransport,
        *,
        timeout_s: float = 60.0,
        poll_s: float = 0.2,
        sleep=time.sleep,
    ) -> Path:
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        deadline = time.monotonic() + timeout_s
        while True:
            self.pump(transport, max_batches=8)
            if self._complete and self._last_written >= self._last_seen:
                if self._last_written > self._last_acked:
                    self.ack(transport)
                self._write_manifest("COMPLETED")
                return self.directory
            if time.monotonic() >= deadline:
                reason = (
                    f"JcrMmr002 event stream did not complete within {timeout_s:g}s "
                    f"(written={self._last_written}, seen={self._last_seen})"
                )
                self.mark_incomplete(reason)
                raise JcrMmr002JournalError(reason)
            sleep(poll_s)

    # ---------------------------------------------------------------- manifest
    def _events_sha256(self) -> str:
        if not self.events_path.is_file():
            return hashlib.sha256(b"").hexdigest()
        return hashlib.sha256(self.events_path.read_bytes()).hexdigest()

    def _write_manifest(self, state: str, reason: str | None = None) -> None:
        start = self._start or {}
        end = self._end or {}
        success = bool(end.get("success", state == "COMPLETED")) if state == "COMPLETED" else False
        manifest = {
            "schema": self.MANIFEST_SCHEMA,
            "episode_id": self.episode_id,
            "task": {
                "name": str(start.get("task_name", "")),
                "language_instruction": str(start.get("instruction", "")),
            },
            "started_timestamp_ns": int(start.get("timestamp_ns", 0)),
            "ended_timestamp_ns": int(end.get("timestamp_ns", 0)),
            "sample_hz": int(start.get("sample_hz", 25)),
            "state": state,
            "success": success,
            "outcome": reason or ("completed" if state == "COMPLETED" else "incomplete"),
            "integrity": {"events_sha256": self._events_sha256()},
            "source": "jcheng.event_journal",
            "complete": state == "COMPLETED",
            "last_written_sequence": self._last_written,
            "last_acked_sequence": self._last_acked,
        }
        self._atomic_write(
            self.manifest_path,
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        )

    def mark_incomplete(self, reason: str) -> None:
        """Record an explicitly incomplete episode; never fabricate success."""
        if self.manifest_path.is_file():
            try:
                existing = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                existing = {}
            if existing.get("state") == "COMPLETED":
                return
        self._write_manifest("INCOMPLETE", reason)


def record_episode(
    transport: EventTransport,
    directory: str | Path,
    episode_id: str,
    *,
    timeout_s: float = 60.0,
    poll_s: float = 0.2,
    enable: Callable[[], None] | None = None,
    during: Callable[[], Any] | None = None,
    disable: Callable[[], None] | None = None,
    sleep=time.sleep,
) -> Path:
    """Record one episode through the journal, with transport enable/disable.

    The journal completes before ``disable`` runs; a timeout leaves an
    INCOMPLETE manifest and still disables the transport. A disable failure is
    swallowed so it cannot mask the recording outcome.

    ``during`` is the live-work hook: it runs after ``enable`` and before
    ``finish``, so a caller can run the controller/inference loop while the
    event stream records. If it raises, the journal is marked INCOMPLETE and
    the transport is still disabled.
    """
    journal = JcrMmr002EventJournal(directory, episode_id)
    if enable is not None:
        enable()
    try:
        if during is not None:
            try:
                during()
            except BaseException as exc:
                try:
                    journal.mark_incomplete(
                        f"recording callback failed: {type(exc).__name__}: {exc}"
                    )
                except Exception:
                    pass
                raise
        return journal.finish(
            transport, timeout_s=timeout_s, poll_s=poll_s, sleep=sleep
        )
    finally:
        if disable is not None:
            try:
                disable()
            except Exception:
                pass


__all__ = [
    "EventTransport",
    "JcrMmr002EventJournal",
    "JcrMmr002JournalError",
    "JcrMmr002JsonLineTransport",
    "record_episode",
]
