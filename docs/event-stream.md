# Canonical episode event stream (D15)

Status: ROS-free consumer landed; mock transport only. No JCR-MMR-002 connection and no
motion authority. Provenance: A16 D15 / `ERCS/jcr-mmr-002-control-r366-sdk` S1/S2;
MVE `phase1-d15` (14 tests).

## Contract

- Every episode starts at `sequence=1` and advances by exactly 1.
- Duplicate publish is idempotent; a gap is a protocol error.
- Each event keeps the JCR-MMR-002 JSON verbatim:
  `{"sequence": N, "json": "<original event>"}`.
- Dataset-ON writes `events.jsonl`, `stream_state.json` and `manifest.json`.
- Dataset-OFF writes the journal and state only; no episode directory/manifest.
- An ACK means "this durable local cursor is fsynced", not "episode completed".

## Persistence order

```text
append events.jsonl -> flush -> fsync
  -> atomic stream_state.json(pending_ack=N)
  -> remote ack(N)
  -> atomic stream_state.json(last_acked=N, pending=0)
```

Atomic writes use a same-directory temp file, `fsync`, `os.replace`, then a
directory `fsync`.

## Recovery

| Crash point | Evidence | Recovery |
|---|---|---|
| after append, before pending state | journal has N, state behind | trust the journal, re-ACK N |
| after pending state, before remote ACK | state.pending=N, remote acked<N | retry ACK N |
| after remote ACK, before confirmed state | remote acked=N, state.pending=N | accept the remote cursor |
| partial tail | bytes after last newline | truncate to the last complete line |
| state ahead of journal | state.last_written > journal | refuse (`EventStreamCursorError`) |
| remote ACK regression | remote acked < local last_acked | refuse |
| episode mismatch | state/remote != bound episode | refuse |

## API

```python
from jcheng_learning.lerobot.event_stream import EventStreamRecorder

rec = EventStreamRecorder(client, token, root, episode_id=ep, journal_only=False)
rec.enable()
rec.pump()      # read -> append/fsync -> pending state -> ACK -> confirmed state
rec.finish()    # drain -> ACK -> manifest (None when journal_only)
rec.close()     # ack_pending + disable
```

`EventStreamClient` is the transport seam: `enable/disable/read/ack/status`.
The JCR-MMR-002 Native IPC adapter is intentionally outside this module.

## Tests

`tests/test_lerobot_event_stream.py` covers 14 cases: happy path, idempotent and
conflicting duplicates, gap, partial tail, append crash, pending retry, remote
ACK ahead/regression, state ahead, episode mismatch, Dataset-OFF, finish drain,
and pump idempotence. Full suite: 162 passed, 4 skipped (optional `lerobot`/`av`).
