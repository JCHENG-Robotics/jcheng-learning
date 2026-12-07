# JCR-MMR-002 event-stream adapter (D15)

Status: Python transport adapter landed; fake bridge tests only. The JCR-MMR-002 Native
IPC bridge is **not** implemented here, and nothing connects to the robot.

## Contract

One JSON object per newline, one connection per request, Unix stream socket.

Request:

```json
{"schema":"jcheng.jcr-mmr-002_event_stream_request.v1","op":"read",
 "token":"consumer-1","episode_id":"s1-run_ep1",
 "after_sequence":0,"max_events":128}
```

Ops: `enable` (`token`, `max_events`), `disable` (`token`), `read` (`token`,
`episode_id`, `after_sequence`, `max_events`), `ack` (`token`, `episode_id`,
`sequence`), `status` (`token`, `episode_id`).

Success:

```json
{"schema":"jcheng.jcr-mmr-002_event_stream_response.v1","ok":true,
 "episode_id":"s1-run_ep1","events":[{"sequence":1,"json":"..."}], ...}
```

Failure:

```json
{"ok":false,"code":"NOT_READY","error":"no episode"}
```

`read` responses must carry `events` as a list of objects with `sequence` and
`json`; anything else is a protocol error. Socket/JSON/`ok:false` failures map
to `EventStreamTransportError`; malformed payloads map to
`EventStreamProtocolError`. The adapter never guesses a cursor.

## Integration

`JcrMmr002JsonLineClient` implements the `EventStreamClient` protocol, so it plugs
into `EventStreamRecorder` unchanged:

```python
client = JcrMmr002JsonLineClient("/run/user/1000/jcr-mmr-002/event_stream.sock")
rec = EventStreamRecorder(client, token, root, episode_id=episode_id)
rec.enable()
rec.pump()
rec.finish()
```

The bridge is responsible for the JCR-MMR-002 Native API calls and for preserving the
sequence/ACK semantics from `docs/event-stream.md`.

## Tests

`tests/test_lerobot_jcr_mmr_002_stream.py` (11): request shapes, read/ack/status,
bridge error mapping, malformed/non-object/empty responses, missing socket,
timeout, and an end-to-end recorder round-trip against a fake bridge.

## Not done

- No C++ bridge, no JCR-MMR-002 Native IPC call, no robot connection.
- The bridge must be qualified on the target with read-only replay before any
  dataset recording is trusted.
