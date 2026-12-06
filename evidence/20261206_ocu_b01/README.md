# OCU-B01 evidence — 2026-12-06

> Offline historical-data experiment. No robot, DDS domain or device. The result
> is an action-prediction comparison, not task success or hardware validation.

- Dataset: `own-real-piper_x-20261129-000004`
- Dataset fingerprint: recorded in `results.json`
- Split: 36 train / 8 validation / 7 test episodes, episode-grouped
- Frozen `k`: 9 (selected on validation only)
- Test: 3 training subsamples (seeds 0–2), horizons 1 and 8, query stride 5
- Evidence level: historical real data, offline (L4 / E4 vocabulary)

## Outcome

Cross-episode state retrieval is **worse** than zero-order hold:

| Horizon | Retrieval arm MAE | ZOH arm MAE | Paired delta (95% CI) |
|---:|---:|---:|---|
| 1 | 0.1306 ± 0.0108 rad | 0.0069 ± 0.0000 rad | +0.1160 [+0.0650, +0.1744] |
| 8 | 0.1612 ± 0.0105 rad | 0.0527 ± 0.0000 rad | +0.1004 [+0.0432, +0.1672] |

H1 is not supported for this formulation. See
[`docs/ocu/B01-HISTORICAL-RETRIEVAL.md`](../../docs/ocu/B01-HISTORICAL-RETRIEVAL.md).

## Files

| File | Contents |
|---|---|
| `protocol.json` | pre-registered protocol and split identity |
| `split-episode.json` | episode-grouped split manifest and leakage checks |
| `split-time-block.json` | time-block robustness split |
| `results.json` | validation table, test runs, paired CIs, data scale, time-block |
| `report.md` | human-readable summary |
| `README.md` | this file |

## What this does not show

- That historical experience is useless; only that absolute-action nearest-state
  retrieval loses to ZOH here.
- Any failure-prediction, phase-recognition or cross-device result; those are
  NOT_READY for lack of labels/data.
- Any real-robot outcome.
