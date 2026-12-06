# OCU-B01 — cross-episode retrieval

- dataset: `own-real-piper_x-20261129-000004`
- frozen k: 9
- split: 36 train / 8 validation / 7 test episodes

## Test (mean over seeds 0-2)

| horizon | retrieval arm MAE (rad) | ZOH arm MAE (rad) | train mean (rad) |
|---:|---:|---:|---:|
| 1 | 0.1306 ± 0.0108 | 0.0069 ± 0.0000 | 0.3730 |
| 8 | 0.1612 ± 0.0105 | 0.0527 ± 0.0000 | 0.3715 |

## Paired delta (retrieval - ZOH, seed 0, episode bootstrap)

- h1: +0.1160 rad, 95% CI [+0.0650, +0.1744], episodes=7
- h8: +0.1004 rad, 95% CI [+0.0432, +0.1672], episodes=7

## NOT_READY

- `failure_prediction`: no failure labels or outcome labels in the shipped native dataset
- `phase_recognition`: no phase labels on disk; labels.jsonl is absent
- `cross_device_transfer`: only one device (piper_x) and one operator session are present locally

## Limitations

- One operator session and one scene; no session- or scene-held-out split exists.
- Action prediction is not task success, grasp success or real-robot performance.
- The retrieval index uses commanded action, not measured next state.
- Episode bootstrap treats episodes as exchangeable; the split is not random over sessions.
