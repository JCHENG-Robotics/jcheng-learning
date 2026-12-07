# JCR-MMR-002 live runtime, Phase A

Phase A wires the already-absorbed pieces to a **fake** JCR-MMR-002 bridge. It proves
the controller's protocol flow, observation validation, action projection,
fault latching and refusal handling without a robot. It is not a hardware
qualification and does not command motion.

## Components

| module | role |
|---|---|
| `lerobot.jcr_mmr_002_bridge` | line-delimited JSON-RPC Unix-socket client (`jcr-mmr-002.bridge.hello`, `jcr-mmr-002.capabilities`, `jcr-mmr-002.*`); sends `ercs.crosslayer.v1`; maps bridge errors to `JcrMmr002BridgeError.code` |
| `lerobot.jcr_mmr_002_runtime` | `JCR-MMR-002VlaController`: lease/session lifecycle, one-step inference, observation assembly, action chunk submission, fault latch, timing samples |
| `tests/jcr_mmr_002_fake_bridge` | deterministic fake bridge (test-only): hello (same source/role enum and lease-bound rule as the C++ bridge), nested capabilities, lease renew/acquire/release, session begin/end, safety, VLA observation, action submit/status/cancel (both `jcr-mmr-002.action.*` and `jcr-mmr-002.vla.action.*` aliases) |

The controller accepts any predictor with `predict(observation)`; a real
`lerobot.inference.PolicyRunner` from `inference.jcr_mmr_002_loader` works because its
default mode is CHUNK. Media is fetched by a caller-supplied callable, so the
live gateway (`lerobot.jcr_mmr_002_media_gateway`) or a local mapping fetcher can be
used without changing the controller.

## One-step flow

```
jcr-mmr-002.bridge.hello → jcr-mmr-002.capabilities
jcr-mmr-002.lease.acquire → jcr-mmr-002.session.begin
per step:
  jcr-mmr-002.lease.renew
  jcr-mmr-002.safety                         # blocked/estop latches a fault
  jcr-mmr-002.vla.observation
    session_id == session
    observation_id > 0, anchor_timestamp_ns > 0
    robot.complete, required domain mask, authorized action mask
    16-D state (B3 order), all cameras present, capture_ns <= anchor
  predictor.predict(snapshot)
  action_chunk_from_canonical(B3 order, deadline, lease/client/policy ids)
  jcr-mmr-002.action.submit
    accepted + sequence/observation correlation
```

`jcr-mmr-002.action.status` / `jcr-mmr-002.action.cancel` are exposed as `status()` / `cancel()`.
`infer_next(task=..., timeout_s=..., poll_s=...)` polls `NOT_READY` without
latching and returns `None` when no newer observation arrives; `sleep` and
`clock` are injectable for tests.

The hello identity is protocol-constrained: `source` is `VLA` and `role` is
`VLA_POLICY` for a lease-bound controller; with `manage_lease=False` the source
must be `NONE`. Other strings are rejected by the bridge with
`INVALID_REQUEST`.

For a read-only / prediction-only step use `infer_once(..., submit=False)`: the
controller still renews the lease, checks safety, validates the observation and
builds the chunk, but never calls `jcr-mmr-002.action.submit`; the result has
`submitted=False`, an empty `ack`, and no latency sample is recorded.

## Fault semantics

| event | latched? |
|---|---|
| `NOT_READY` observation | no (`JCR-MMR-002NotReady`); metrics `record_not_ready` |
| safety blocked / safety query failed | yes (`JCR-MMR-002SafetyStop`) |
| lease renew/acquire failed | yes (`JCR-MMR-002LeaseError`) |
| observation incomplete/media stale/missing | yes (`JCR-MMR-002ObservationError`) |
| predictor error / invalid chunk / non-finite | yes (`JcrMmr002PolicyOutputError`) |
| prediction timeout | yes (`JCR-MMR-002InferenceTimeout`); use a **fresh** predictor |
| submit error | yes (bridge error propagates) |
| JCR-MMR-002 rejects the chunk | yes (`JCR-MMR-002ActionRejected`, carries ack + chunk) |
| ack correlation mismatch | yes (`JcrMmr002RuntimeError`) |

`clear_fault()` is explicit. A fault never auto-recovers: the operator must
re-establish safety/lease first. Metrics are optional and structurally
compatible with `inference.jcr_mmr_002_metrics.JCR-MMR-002InferenceMetrics` (`record`,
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

A real `jcr_mmr_002_lerobot_bridge --fake` (C++ bridge, fake backend; no hardware) was
started on the 3090 at `/tmp/jcr-mmr-002-phaseb-bridge.sock`. The controller connected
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
`phase1-piperx-absorb/verify-a1/jcr_mmr_002_real_policy_20261205/`.

## Live recording composition

`record_episode(..., during=run_controller)` (journal PR #52) is the recording
entry point: it enables the event stream, runs the controller loop, then
finishes and ACKs the journal before disabling the stream. A callback failure
marks the journal INCOMPLETE and still disables the stream.

A local merge of the journal and runtime branches was verified with a fake
event transport: `enable → during → disable`, journal `COMPLETED` with
`last_written=3` / `last_acked=3`, and one controller step with sequence 1 and a
2-knot chunk. Evidence:
`phase1-piperx-absorb/verify-a1/jcr_mmr_002_live_recording_20261205/`.

## Tests

```bash
uv run --frozen --extra test python -m pytest -q tests/test_jcr_mmr_002_runtime.py
```

31 cases: client handshake/error/id mismatch, lease/session lifecycle,
end-to-end chunk build, sequence/timing, `NOT_READY`, safety stop, media
missing/after-anchor, unauthorized domain, incomplete observation, rejection,
ack mismatch, submit/lease/predict failures and timeout, bad action shape,
non-finite actions, `manage_lease=False`, dry-run without submit, `infer_next` polling/timeout, invalid hello source/role.
