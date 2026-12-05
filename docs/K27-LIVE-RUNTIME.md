# K27 live runtime, Phase A

Phase A wires the already-absorbed pieces to a **fake** K27 bridge. It proves
the controller's protocol flow, observation validation, action projection,
fault latching and refusal handling without a robot. It is not a hardware
qualification and does not command motion.

## Components

| module | role |
|---|---|
| `lerobot.k27_bridge` | line-delimited JSON-RPC Unix-socket client (`k27.bridge.hello`, `k27.capabilities`, `k27.*`); sends `ercs.crosslayer.v1`; maps bridge errors to `K27BridgeError.code` |
| `lerobot.k27_runtime` | `K27VlaController`: lease/session lifecycle, one-step inference, observation assembly, action chunk submission, fault latch, timing samples |
| `tests/k27_fake_bridge` | deterministic fake bridge (test-only): hello (same source/role enum and lease-bound rule as the C++ bridge), nested capabilities, lease renew/acquire/release, session begin/end, safety, VLA observation, action submit/status/cancel (both `k27.action.*` and `k27.vla.action.*` aliases) |

The controller accepts any predictor with `predict(observation)`; a real
`lerobot.inference.PolicyRunner` from `inference.k27_loader` works because its
default mode is CHUNK. Media is fetched by a caller-supplied callable, so the
live gateway (`lerobot.k27_media_gateway`) or a local mapping fetcher can be
used without changing the controller.

## One-step flow

```
k27.bridge.hello → k27.capabilities
k27.lease.acquire → k27.session.begin
per step:
  k27.lease.renew
  k27.safety                         # blocked/estop latches a fault
  k27.vla.observation
    session_id == session
    observation_id > 0, anchor_timestamp_ns > 0
    robot.complete, required domain mask, authorized action mask
    16-D state (B3 order), all cameras present, capture_ns <= anchor
  predictor.predict(snapshot)
  action_chunk_from_canonical(B3 order, deadline, lease/client/policy ids)
  k27.action.submit
    accepted + sequence/observation correlation
```

`k27.action.status` / `k27.action.cancel` are exposed as `status()` / `cancel()`.
`infer_next(task=..., timeout_s=..., poll_s=...)` polls `NOT_READY` without
latching and returns `None` when no newer observation arrives; `sleep` and
`clock` are injectable for tests.

The hello identity is protocol-constrained: `source` is `VLA` and `role` is
`VLA_POLICY` for a lease-bound controller; with `manage_lease=False` the source
must be `NONE`. Other strings are rejected by the bridge with
`INVALID_REQUEST`.

For a read-only / prediction-only step use `infer_once(..., submit=False)`: the
controller still renews the lease, checks safety, validates the observation and
builds the chunk, but never calls `k27.action.submit`; the result has
`submitted=False`, an empty `ack`, and no latency sample is recorded.

## Fault semantics

| event | latched? |
|---|---|
| `NOT_READY` observation | no (`K27NotReady`); metrics `record_not_ready` |
| safety blocked / safety query failed | yes (`K27SafetyStop`) |
| lease renew/acquire failed | yes (`K27LeaseError`) |
| observation incomplete/media stale/missing | yes (`K27ObservationError`) |
| predictor error / invalid chunk / non-finite | yes (`K27PolicyOutputError`) |
| prediction timeout | yes (`K27InferenceTimeout`); use a **fresh** predictor |
| submit error | yes (bridge error propagates) |
| K27 rejects the chunk | yes (`K27ActionRejected`, carries ack + chunk) |
| ack correlation mismatch | yes (`K27RuntimeError`) |

`clear_fault()` is explicit. A fault never auto-recovers: the operator must
re-establish safety/lease first. Metrics are optional and structurally
compatible with `inference.k27_metrics.K27InferenceMetrics` (`record`,
`record_failure`, `record_not_ready`).

## What Phase A does not do

- no real bridge, no Native SDK, no robot, no motion authorization;
- no real camera capture (tests return zero images);
- no live recording loop composition (journal/writer/media gateway exist but
  are not wired into the controller yet);
- no timing calibration against the real bridge clock.

Phase B needs the real endpoint, a powered-but-not-moving bridge, the camera
sensor-id map and the checkpoint; it then runs observation + prediction with
action submission disabled, followed by an operator-authorized low-speed step.

## Phase B dry-run result (2026-12-05)

A real `k27_lerobot_bridge --fake` (C++ bridge, fake backend; no hardware) was
started on the 3090 at `/tmp/k27-phaseb-bridge.sock`. The controller connected
with source `VLA` / role `VLA_POLICY`, acquired lease 43, opened session 501,
received observation 1001 with a 16-D state and a 4x4 `head_rgb` image, and
built a 2-knot dry-run chunk with `submit=False`. Timings: observation ~0.14 ms,
media ~0.08 ms, prediction ~0.01 ms, observation age ~1.1 ms. A second run with
`submit=True` (still `--fake`, no hardware) was accepted: `accepted=true`,
`accepted_knot_count=2`, `lifecycle_state=ACCEPTED`, `status=ACCEPTED`, then
`cancel` returned `ok=true`; the fake backend has `hardware_domain_mask=0`, so
no motion was possible. Disconnect ended the session and released the lease
with no fault.

## Real-policy dry run (2026-12-05)

The real `ckpt_pi05_1003_20000` (`pretrained_model_ema`) was loaded on the 5090
(CPU) with `lerobot 0.7.1` and passed to the controller as the predictor, using
an in-process fake bridge and synthetic zero images. `infer_once(submit=False)`
returned a 50-knot chunk with real joint values (prediction ~2.03 s on CPU,
observation age ~0.2 ms, media skew 0.05 s). The first attempt found a real
integration bug: the pure adapter's `PolicyObservation` lacks
`task_version`, which `lerobot.inference.PolicyRunner` expects; the controller
now converts to the upstream `ObservationSnapshot` when lerobot is installed
and keeps the pure dataclass otherwise. Evidence:
`phase1-piperx-absorb/verify-a1/k27_real_policy_20261205/`.

## Live recording composition

`record_episode(..., during=run_controller)` (journal PR #52) is the recording
entry point: it enables the event stream, runs the controller loop, then
finishes and ACKs the journal before disabling the stream. A callback failure
marks the journal INCOMPLETE and still disables the stream.

A local merge of the journal and runtime branches was verified with a fake
event transport: `enable → during → disable`, journal `COMPLETED` with
`last_written=3` / `last_acked=3`, and one controller step with sequence 1 and a
2-knot chunk. Evidence:
`phase1-piperx-absorb/verify-a1/k27_live_recording_20261205/`.

## Tests

```bash
uv run --frozen --extra test python -m pytest -q tests/test_k27_runtime.py
```

31 cases: client handshake/error/id mismatch, lease/session lifecycle,
end-to-end chunk build, sequence/timing, `NOT_READY`, safety stop, media
missing/after-anchor, unauthorized domain, incomplete observation, rejection,
ack mismatch, submit/lease/predict failures and timeout, bad action shape,
non-finite actions, `manage_lease=False`, dry-run without submit, `infer_next` polling/timeout, invalid hello source/role.
