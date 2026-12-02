# HXM-E02 — residual action learning report

> Offline command-target prediction only. The state channel is a command cache;
> no physical accuracy, dynamics or task-success claim is made.

## 1. Protocol

Cross-session split from HXM-20261202: train `0813/0814/0815/0817`, validate
`0818`, test `0826`. Input is the past 10 actions; the model predicts a delta
from the last action and the delta is added back at inference. Three seeds per model/horizon.

Baselines are recomputed on the same windows with the profile envelope clip.

## 2. Results (mean over seeds)

| model | chunk | seeds | h8 MAE | h16 MAE | h32 MAE |
|---|---|---|---|---|---|
| residual MLP | 8 | 3 | 0.02264 | – | – |
| residual TCN | 8 | 3 | **0.02066** | – | – |
| residual MLP | 16 | 3 | 0.02483 | 0.05125 | – |
| residual TCN | 16 | 3 | 0.02446 | 0.04930 | – |
| residual TCN | 32 | 3 | 0.02870 | 0.05392 | **0.09855 ± 0.00088** |
| residual MLP | 32 | 3 | 0.02953 | 0.05706 | **0.10528 ± 0.00193** |
| CV baseline | 8/16/32 | – | **0.01774** | **0.04696** | 0.11456 |

- At **h8 and h16**, constant velocity wins.
- At **h32**, both c32 residual models beat CV on teacher-forced windows:
  TCN 0.09855 ± 0.00088 and MLP 0.10528 ± 0.00193 vs CV 0.11456. This is a
  narrow, horizon-specific result, not a general neural advantage.
- The residual TCN is better than the absolute TCN reference
  (h8 0.02066 vs 0.02170), so the residual parameterisation helps, but not enough
  to overtake CV at short horizons.

## 3. Autoregressive rollout

The c32 residual TCN has a teacher-forced h32 of 0.0986, but an autoregressive
100-step rollout reaches **h32 0.205, h100 0.530** (mean over seeds; seed h100 range 0.479–0.599). ZOH/CV
rollouts are more stable (HXM reference: ZOH h100 0.280, CV 0.344). The
teacher-forced win does not survive closed-loop feedback; the model compounds its
own errors.

## 4. Failures and variance

- Chunk-32 training is the slowest and most variable; seeds differ by more than
  the h8/h16 gap.
- The residual MLP is consistently worse than the TCN at every horizon.
- No seed beats CV at h8 or h16.
- The c32 advantage is teacher-forced only; no seed is a stable 100-step
  generator.

## 5. Verdict

**Negative result, with one narrow exception.** Residual learning improves the
neural family but does not establish a robust advantage over constant velocity.
The h32 teacher-forced win is recorded, not promoted. A closed-loop or
task-success benchmark is required before any policy claim.

Artifacts: `results.jsonl`, `leaderboard.json`, checkpoints `*.pt` under
`$HXM_OPERATOR_ROOT/artifacts/e02/`.
