# Benchmark report — ArmPi held-out action error (recorded)

> Result: **inconclusive** — suite declares no thresholds; the result is informational.
> Suite: `m2-action-error-v1` at level L4, data source `recorded`.
> Operator: JerichoCheng · Host: RTX 3060 laptop · Generated: 2026-11-30T03:47:46Z.
> Dataset: `/home/jerichocheng/01_Projects/jcheng-robotics/jcheng-learning/evidence/20261130_m2-formal-train/samples.jsonl` — 388 samples, 0 trials, sha256 `0c5575131759ac6dfff61c4dd9accbaa9b5dd6a4ed59731e4a0d0c4b5d23d0f7`.
> Suite spec: `/home/jerichocheng/01_Projects/jcheng-robotics/jcheng-learning/docs/m2/suites/m2-action-error-v1.yaml`, sha256 `2f9f1237d6de82a7c6104d058a68c77501090fe11a89b320afe96e8b83a5e2d2`.

## Metrics

| Metric | Aggregate | Value | Unit |
|---|---|---:|---|
| `action_mae_rad` | count | 388 | rad |
| `action_mae_rad` | mean | 0.167996 | rad |
| `action_mae_rad` | p50 | 0.119919 | rad |
| `action_mae_rad` | p95 | 0.556289 | rad |
| `action_mae_rad` | max | 0.73827 | rad |
| `action_mae_rad` | min | 0.0303585 | rad |
| `action_rmse_rad` | count | 388 | rad |
| `action_rmse_rad` | mean | 0.255727 | rad |
| `action_rmse_rad` | p50 | 0.191579 | rad |
| `action_rmse_rad` | p95 | 0.80351 | rad |
| `action_rmse_rad` | max | 0.989621 | rad |
| `action_rmse_rad` | min | 0.0426509 | rad |

## Thresholds

| Metric | Aggregate | Rule | Actual | Result |
|---|---|---|---:|---|
| — | — | — | — | — |

## Limitations

- Thresholds must be registered here before the held-out data is collected.
- Empty thresholds make the benchmark result inconclusive, not pass.
- own-real data must have state.truth_source=bus_read.
- No hardware motion, closed-loop success or safety claim.
- The dataset is an external recording identified by SHA-256; the report does not verify how it was captured.
- A benchmark threshold is a project gate, not a safety certification.

## Notes

- Formal M2 checkpoint 008000 (model.safetensors sha256:29de9ffe...b25ec4), dataset own-real-piper_x-20261129-000004 root_sha256:262318c9..., eval seed 0, 388 held-out frames. Empty thresholds -> inconclusive by suite design; not an acceptance.

---

This is a benchmark report, not an acceptance report. It does not replace the source repository's `ACCEPTANCE.md`.
