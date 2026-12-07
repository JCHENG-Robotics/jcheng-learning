# Historical regression suite — Task B

> The validated HXM-20261202 stress cases are now a leveled, offline System
> capability. It uses `MockStack`/`MockStreamingBridge` only; no DDS, device,
> vendor stack or real-robot motion.

## 1. What was built

`jcheng-system` PR #140 adds:

- `scripts/historical_regression.py` with `smoke`, `regression` and `full`;
- `tests/test_historical_regression_fixture.py` (synthetic 16-joint fixture);
- `docs/HISTORICAL-REGRESSION.md`;
- `evidence/20261203_historical_regression/` (smoke/regression/full reports).

## 2. Levels

| level | episodes | cases | recorded result |
|---|---|---|---|
| smoke | 1 | nominal + stop | all COMPLETED, 0.2 s |
| regression | 8 (one per session) | all cases | all nominal COMPLETED, 1.4 s |
| full | 32 (four per session) | all cases | all nominal COMPLETED, 5.5 s |

Cases: rate limit, duplicate idempotency key, out-of-order skip/rewind, stale
state, lease expiry, lease revoke, operator stop, terminal semantics.

## 3. What the run confirmed

- Nominal replay: **all selected episodes COMPLETED** after time-scaling; the
  0.08 rad rule was not relaxed.
- Rate limit: `ABORTED/RATE_LIMITED`, active cleared after the F5-05 fix;
  `finish()` returns None.
- Duplicate key: accepted twice at the frame level (documented interface gap,
  not changed here).
- Out-of-order: skip and rewind accepted within distance limits (documented
  interface gap).
- Stale state, lease expiry, lease revoke and operator stop: ABORTED/REJECTED
  with the expected latch.
- Operator stop: `backend_confirmed`, `SAFETY_STOP_LATCHED`.

## 4. Safety and boundaries

- The external JCR-MMR-002 corpus is not committed; the manifest SHA-256 and episode ids
  are recorded instead.
- The 16-joint `historical_bench` profile is a run-local test fixture, not a
  device profile. Raw trajectories never reach an incompatible device.
- The harness does not enable a production gate. Promotion needs a separate
  Board decision and a stable corpus hash.

## 5. Gaps

- Frame idempotency and ordering remain interface-semantics questions (F5-02/
  F5-03); the harness records the current behavior, not a new contract.
- The 20 commands/s cap is a system setting; the harness paces at 19 Hz.
- The C++ executor and real gateway are not exercised.

PR: https://github.com/JCHENG-Robotics/jcheng-system/pull/140
