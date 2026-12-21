# OCU-B01 — cross-episode historical retrieval

> Status: offline, historical real data, one operator session. No robot, DDS or
> device was contacted. This is an action-prediction result, not a task-success
> or hardware result.
>
> **Erratum (2026-12-19, audit F2-0004).** The dataset's
> `truth_source=bus_read` label was contradicted by
> `docs/KIC-HISTORICAL-DATA-AUDIT.md`: `measurements.jsonl` copied the state
> vector, so this is legacy copied-state data, not independent measurement.
> The recorded analysis is preserved but carries that provenance limitation.
> See [ERRATA](../ERRATA.md).

## 1. Question and hypothesis

**H1 (narrow form).** A state retrieved from other episodes predicts a future
commanded action better than carrying the current command forward.

**Falsification criterion (pre-registered).** Cross-episode retrieval has a
lower mean arm MAE than zero-order hold (ZOH) on the held-out episodes, with a
paired episode-bootstrap 95% CI excluding zero. Any other outcome leaves H1
unsupported for this formulation.

## 2. Data

| Item | Value |
|---|---|
| Dataset | `own-real-piper_x-20261129-000004` |
| Source class | `own-real`, legacy copied-state (`truth_source=bus_read` label contradicted by KIC audit — see [ERRATA](../ERRATA.md)) |
| Episodes / frames | 51 / 25,541 |
| State / action | 7-D: 6 arm joints (rad) + gripper (m) |
| Rate | 30 fps |
| Task label | `商品整理` (single task) |
| Outcome labels | `unknown` for every episode |
| Phase labels | none on disk |
| Sessions / devices / scenes | 1 / 1 / 1 |

Splits are episode-grouped, never frame-grouped. The manifest is
`evidence/20261206_ocu_b01/split-episode.json`; 36 train / 8 validation / 7 test
episodes, dataset fingerprint and manifest hash recorded. The native metadata
does not carry dataset-level session/device/scene ids, so session- and
scene-held-out splits are **NOT_APPLICABLE**, not approximated.

## 3. Method

- Index: training states (stride 2), standardized per dimension; nearest
  neighbours by Euclidean distance in state space.
- Retrieval prediction: mean future action of the `k` nearest training states,
  at horizon 1 or 8 frames (33 ms / 267 ms).
- Baselines: ZOH (the current commanded action) and the training mean action.
- `k` selected on the validation split only from {1, 3, 5, 9}, minimising the
  mean arm MAE over horizons 1 and 8. Frozen `k = 9`.
- Test: one protocol, three independent 80% training subsamples (seeds 0–2),
  query stride 5. Uncertainty: 10,000-draw episode bootstrap.

**Protocol amendment (recorded).** The split allocator was corrected before the
final run so coarse time-block groups cannot leave the validation split empty.
The change affects group assignment only; the metric, model, `k` grid and test
protocol were unchanged. The reported run is the post-correction run. An
earlier exploratory run is not used for any claim.

## 4. Results

Mean over the three training subsamples, test episodes:

| Horizon | Retrieval arm MAE | ZOH arm MAE | Train mean |
|---:|---:|---:|---:|
| 1 frame | 0.1306 ± 0.0108 rad | **0.0069 ± 0.0000 rad** | 0.3730 rad |
| 8 frames | 0.1612 ± 0.0105 rad | **0.0527 ± 0.0000 rad** | 0.3715 rad |

Paired per-episode delta (retrieval − ZOH), seed 0:

| Horizon | Delta | 95% CI | Episodes |
|---:|---:|---|---:|
| 1 | +0.1160 rad | [+0.0650, +0.1744] | 7 |
| 8 | +0.1004 rad | [+0.0432, +0.1672] | 7 |

Gripper MAE is also worse for retrieval (0.0082 m vs 0.0005 m at h1; 0.0131 m
vs 0.0044 m at h8); the arm result is the primary metric.

Data scale (seed 0): retrieval remains worse than ZOH at 10, 20 and 36 training
episodes; the full table is in `results.json` under `data_scale`. The
time-block split gives the same direction. The frozen `k` sits at the grid
boundary (9); a wider grid is a future protocol, not a post-hoc correction.

Validation selected `k = 9` on validation; test was not used for selection.

## 5. Interpretation

**H1 is not supported.** On this dataset and metric, a nearest-state neighbour
from other episodes predicts the future command substantially worse than the
current command. The likely reason is structural: at 30 fps the commanded
action is nearly piecewise constant, so ZOH is a strong no-history baseline,
while absolute joint commands at a similar proprioceptive state differ across
episodes and task phases. This does **not** show that historical experience is
useless; it falsifies one specific retrieval formulation (absolute action,
state-only distance, episode-crossing neighbours).

The negative result is reported as the finding. No test-set tuning was
performed to reverse it.

## 6. NOT_READY hypotheses

| Hypothesis | Status | Missing condition |
|---|---|---|
| H2 visual contribution to phase recognition | NOT_READY | no phase labels; `labels.jsonl` absent |
| H3 failure prediction with failure trajectories | NOT_READY | every episode is `outcome=unknown`; no failure labels |
| H4 cross-device / cross-scene transfer | NOT_READY | one device, one operator session, one scene locally |
| H5 experience-based decision improves execution | NOT_READY | no closed-loop offline task with measured success |

Recording these as NOT_READY is deliberate; synthetic labels would not answer
the questions.

## 7. Reproduce

```bash
cd jcheng-learning
PYTHONPATH=src python3 scripts/ocu_b01_retrieval.py \
  --dataset /home/jerichocheng/datasets/jcheng-native/own-real-piper_x-20261129-000004 \
  --out evidence/20261206_ocu_b01
```

Artifacts: `protocol.json`, `split-episode.json`, `split-time-block.json`,
`results.json`, `report.md`, `README.md`.

## 8. Threats to validity

- Seven test episodes: episode bootstrap is coarse; the CI is wide.
- One operator session: episode exchangeability overstates independence.
- The retrieval index stores commanded actions; measured next state is not the
  target.
- The task is single-label; phase-conditional retrieval was not tested.
- `k` at the grid boundary suggests the validation optimum may lie higher;
  extending it now would be a new protocol.
