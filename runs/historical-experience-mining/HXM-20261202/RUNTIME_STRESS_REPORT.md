# Runtime stress report — historical motion through `jcheng_system_core`

> Harness: `MockStack` + `MotionArbiter` + `MockStreamingBridge` +
> `StreamingSession` + the learning-side `RefillEnvelope`. No ROS, no DDS, no
> hardware, no lease on a real robot. The 16-joint `jcr-mmr-002_bench` profile is a
> run-local test fixture mirroring the recorded bounds, not a production profile.
> The stock 0.08 rad start-distance rule and the 20 commands/s cap were **not**
> relaxed.

## 1. Results

| case | observation | reason / metric | step | outcome |
|---|---|---|---|---|
| nominal replay (19 Hz, 4x slowdown) | 15,388 accepted | p50 32.9 µs / p95 43.4 µs | max step 0.0387 rad | COMPLETED |
| raw 25 Hz largest step | 7/8 rejected | START_STATE 0.083–0.118 rad | - | ABORTED |
| rate limit 19/20/25/50 Hz | 19 passes; 20, 25, 50 hit RATE_LIMITED | 21st command in 1 s | - | REJECTED (soft) |
| lease expiry | frame 6 | LEASE_EXPIRED | - | ABORTED + latch |
| lease revoke | mid-stream | LEASE_REVOKED | - | ABORTED + latch |
| operator stop | mid-stream | SAFETY_STOP_LATCHED | - | ABORTED + latch |
| stale state | 0.6 s without sync | STATE_STALE | - | ABORTED + latch |
| duplicate / same key | 4 bus frames | no dedupe | - | accepted |
| out-of-order skip/rewind | accepted | no sequence check | - | accepted |
| session underrun | - | MOTION_OUTCOME_UNKNOWN | - | terminal |
| hold without ack | - | MOTION_OUTCOME_UNKNOWN | - | terminal |
| fault report | - | FAULT | - | terminal |
| long run | 3,484/3,484 frames | 0.181 s wall | 137.1 MB RSS | COMPLETED |

The nominal path is healthy: 15,388 frames accepted with a p50 32.9 µs in-process
call time, p95 43.4 µs, max step 0.039 rad. The long run (3,484 frames) completes
in 0.18 s wall with 137 MB peak RSS. Lease, stop, stale-state and session-terminal
semantics all behave as designed.

## 2. Findings

### F5-01 (high, compatibility) — raw 25 Hz motion exceeds the 0.08 rad rule

7 of 8 probed episodes reject their largest 25 Hz step; 88.7% of all 978 episodes
contain at least one step >0.08 rad (median fraction 1.0%, p90 3.6%). A producer
must interpolate or time-scale the historical trajectory before streaming. This
is a **producer contract** finding, not a reason to relax the safety rule.

### F5-04 (high, throughput) — the default cap is 20 commands/s

`MotionArbiter(max_commands_per_second=20)` rejects the 21st command inside a 1 s
window. A 25 Hz producer is 25% above the default; a 100 Hz interpolation is 5x
above it. The measured boundary is 19 Hz pass, 20/25/50 Hz fail. The cap is a
constructor argument, but it is not part of the streaming contract.

### F5-05 (high, terminal semantics) — a rate-limited frame is soft, and `finish()` can report COMPLETED

At frame 20 the command is `REJECTED/RATE_LIMITED`, the active motion survives,
a later frame is accepted, and `finish()` returns `COMPLETED`. A dropped frame in
an otherwise successful motion is invisible to the producer. Recommended fix:
make a rejected stream frame terminal, or carry a dropped-frame count in the
terminal result. A red/green regression test is proposed, not applied.

### F5-02 (medium, idempotency) — `stream()` does not de-duplicate

`start()` caches by idempotency key; `stream()` does not. An identical replay and
a same-key/different-payload frame are both accepted (4 bus frames). The
executor/session may own sequencing, but the ROS-free arbiter does not.

### F5-03 (low, ordering) — no frame-order enforcement

A forward one-frame skip and a one-frame rewind are both accepted when each step
stays inside the distance/rate limits. Producer/executor must carry sequence
identity.

## 3. Regression corpus

`data/regression_corpus_manifest.json` lists the 8 probe episodes (one per
dataset), the 19 Hz interpolation, and the 4x slowdown used to keep every step
inside the stock rule. The harness is
`scripts/phase5_runtime.py`; the full results are
`data/runtime_stress.json` and `data/failure_catalog.json`.

## 4. Suggested follow-up (not applied)

1. Add a frame-level `RATE_LIMITED` regression test to `jcheng-system` and decide
   whether it is terminal.
2. Add a streaming contract note: `<=19 Hz` pacing, interpolation requirement,
   and frame sequence identity.
3. Re-run the same corpus against the C++ `StreamingSession`/executor path, not
   only the ROS-free mock, under an approved dry-run session.
