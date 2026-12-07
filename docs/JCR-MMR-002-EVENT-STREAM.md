# JCR-MMR-002 event stream: ecosystem client vs B3 recorder

The JCR-MMR-002 event stream exists in three layers. The ecosystem had the transport and
the recording state machine; the durable journal was the missing piece.

| Layer | Ecosystem | B3 `lerobot-jcr-mmr-002` |
|---|---|---|
| transport | `JCR-MMR-002JsonLineClient` (`enable`/`read`/`ack`/`status` over Unix JSON-line) | `JCR-MMR-002EventStreamClient` over the bridge |
| recording state | `RecordingSession` (branch `feat/recording-session-semantics`): begin/append/finish/ack/abandon, capacity fail-closed, unaсked blocks new episode | `JCR-MMR-002EventStreamRecorder` state machine around the journal |
| durable journal | **missing** | append-only `events.jsonl`, fsync before ACK, `last_written`/`last_acked`/`pending_ack` state, tail repair, COMPLETE/INCOMPLETE manifest with events SHA-256 |
| media/record loop | `record_episode` (enable/`finish`/disable) + separate `annot`/writer layers | `record_jcr-mmr-002_episode` + media fetcher |

`JCR-MMR-002EventJournal` fills the durable-journal gap without owning a socket or a
session:

- `append()` validates contiguous sequences and JSON payloads, writes each
  event as a canonical JSON line and fsyncs before returning;
- `ack()` persists `pending_ack`, calls the transport, then clears it;
- `pump()` reads batches, appends, and ACKs only durably written events;
- `finish()` waits for `complete`, then writes a COMPLETE manifest with the
  events SHA-256; timeout writes an INCOMPLETE manifest and raises;
- a partial trailing line from a crash is truncated before replay;
- `JCR-MMR-002JsonLineTransport` adapts the token-based `JCR-MMR-002JsonLineClient`.

```python
from jcheng_learning.lerobot.jcr-mmr-002_journal import JCR-MMR-002EventJournal, JCR-MMR-002JsonLineTransport

transport = JCR-MMR-002JsonLineTransport(client, token)
journal = JCR-MMR-002EventJournal("/data/episodes/ep-1", "ep-1")
journal.pump(transport)
journal.finish(transport, timeout_s=60)
```

The journal is transport-agnostic; compose it with `RecordingSession` for the
episode state machine. It does not open a socket, fetch media or write a
dataset.

`record_episode()` is the one-episode recording helper: it enables the stream,
drains it through `finish()`, and always disables it while propagating any
error. If `enable()` itself fails, `disable()` is not called.

```python
from jcheng_learning.lerobot.jcr-mmr-002_journal import record_episode

out = record_episode(
    transport,
    "/data/episodes/ep-1",
    "ep-1",
    enable=lambda: client.enable("ep-1"),
    disable=lambda: client.disable("ep-1"),
    timeout_s=60,
)
```

A timeout still calls `disable()` and leaves an INCOMPLETE manifest before
raising, so a failed episode can never keep the stream enabled.

`during` is the live-work hook: it runs after `enable()` and before `finish()`,
so a controller/inference loop can run while the event stream records. If it
raises, the journal is marked INCOMPLETE and the transport is still disabled.

```python
def run_episode():
    with controller:                       # JCR-MMR-002VlaController from #55
        while not done:
            controller.infer_next(task="pick", timeout_s=1.0)

record_episode(
    transport, "/data/episodes/ep-1", "ep-1",
    enable=lambda: client.enable("ep-1"),
    during=run_episode,
    disable=lambda: client.disable("ep-1"),
)
```

The event stream is still recorded by the bridge/JCR-MMR-002 side; `during` only keeps
the live loop running for the duration of the episode.
