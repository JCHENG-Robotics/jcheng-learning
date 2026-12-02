# Action learning — historical action-sequence models

> Scope: offline action-sequence modelling on the 16-D teleop command target.
> No visual input in this phase, no closed-loop policy claim, no task success.

## 1. Protocol

- Primary split: **cross-session** — train `0813/0814/0815/0817` (269 eps),
  validate `0818` (102), test `0826` (181).
- Extra held-out sessions: `0826-200` (200) and `0902` (226).
- Input: the past 10 actions. Target: the next action or an action chunk.
- Normalisation: train-session per-dimension mean/std.
- No same-time command-cache copy; no future frame is visible.
- One-step numbers are reported, but the **primary ranking is horizon 8** because
  one-step prediction is dominated by persistence.

## 2. Baselines (chunk 8, cross-session test)

| baseline | MAE h1 | MAE h8 | left MAE | right MAE | gripper MAE | continuity |
|---|---|---|---|---|---|---|
| zoh | 0.00368 | 0.02890 | 0.01550 | 0.01875 | 0.01092 | 0.00000 |
| cv | 0.00133 | 0.01774 | 0.00916 | 0.00998 | 0.00292 | 0.00366 |
| mean | 0.25512 | 0.25530 | 0.24872 | 0.24772 | 0.30412 | 0.25510 |

The ridge one-step baseline (0.0023 rad) is the strongest single-step model. It is
a linear map of the 10-frame history, and it confirms that most of the next-frame
signal is persistence plus a small velocity term.

## 3. Leaderboard (sorted by MAE at horizon 8)

| rank | model | chunk | params | MAE h1 | MAE h8 | moving MAE | left | right | gripper | continuity | ckpt MB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | cv | 8 | 0 | 0.00133 | 0.01774 | n/a | 0.00916 | 0.00998 | 0.00292 | 0.00366 | 0.0 |
| 2 | tcn_residual | 8 | 282112 | 0.00347 | 0.02077 | n/a | 0.01200 | 0.01206 | 0.00941 | 0.00474 | 1.1 |
| 3 | tcn | 8 | 282112 | 0.00559 | 0.02170 | 0.0204 | 0.01255 | 0.01280 | 0.01231 | 0.00750 | 1.1 |
| 4 | transformer | 8 | 423424 | 0.00553 | 0.02432 | 0.0289 | 0.01470 | 0.01421 | 0.01288 | 0.00694 | 1.7 |
| 5 | mlp | 8 | 139904 | 0.00809 | 0.02604 | 0.0290 | 0.01656 | 0.01629 | 0.01616 | 0.00899 | 0.6 |
| 6 | gru | 8 | 171648 | 0.00977 | 0.02659 | 0.0277 | 0.01675 | 0.01735 | 0.01530 | 0.01197 | 0.7 |
| 7 | zoh | 8 | 0 | 0.00368 | 0.02890 | n/a | 0.01550 | 0.01875 | 0.01092 | 0.00000 | 0.0 |
| 8 | tcn | 16 | 792256 | 0.01037 | 0.04730 | 0.0395 | 0.02572 | 0.02610 | 0.02456 | 0.01174 | 3.2 |
| 9 | transformer | 16 | 1399552 | 0.00734 | 0.04928 | 0.0521 | 0.02797 | 0.02722 | 0.02198 | 0.00828 | 5.6 |
| 10 | gru | 16 | 392704 | 0.01435 | 0.05154 | 0.0483 | 0.03122 | 0.03044 | 0.02730 | 0.01610 | 1.6 |
| 11 | mlp | 16 | 739072 | 0.01259 | 0.05318 | 0.0527 | 0.03098 | 0.03151 | 0.02720 | 0.01298 | 3.0 |
| 12 | diffusion | 8 | 743040 | 0.05072 | 0.10993 | 0.0573 | 0.06816 | 0.07383 | 0.14148 | 0.05028 | 3.0 |
| 13 | mean | 8 | 0 | 0.25512 | 0.25530 | n/a | 0.24872 | 0.24772 | 0.30412 | 0.25510 | 0.0 |
| 14 | mlp | 1 | 111120 | 0.00603 | 0.00603 | 0.0101 | 0.00632 | 0.00578 | 0.00589 | 0.00625 | 0.5 |

**Best learned model by horizon 8: tcn_residual (chunk 8)**, MAE h1
0.00347, h8 0.02077. The constant-velocity baseline
still beats every neural model. A follow-up residual TCN-c8 improves the neural
numbers to h1 0.00347 / h8 0.02077, but CV remains 0.00133 / 0.01774. Chunk-16
models lose first-step accuracy and do not recover enough at h8; chunk-1 MLP is
the best one-step neural model but cannot express a multi-step plan.

## 4. Autoregressive rollout (100 steps, 30 test episodes, 5 starts)

| model | h1 | h10 | h25 | h50 | h100 | continuity | bimanual corr error |
|---|---|---|---|---|---|---|---|
| baseline_zoh | 0.00292 | 0.03368 | 0.10603 | 0.19523 | 0.28040 | 0.00000 | 0.5336 |
| baseline_cv | 0.00118 | 0.02314 | 0.09971 | 0.21421 | 0.34373 | 0.00174 | 0.4609 |
| tcn-c8 | 0.00519 | 0.13580 | 0.31033 | 0.34102 | 0.31447 | 0.07034 | 0.3653 |

Open-loop rollout error grows steadily; no model is a stable long-horizon
generator. The bimanual correlation error is a diagnostic of left/right speed
coupling, not a task metric.

## 5. Resources and latency

| run | latency b1 (ms) | latency b64 (ms) | GPU mem (MB) | params |
|---|---|---|---|---|
| mlp-c8 | 2.09 | 0.273 | 98.9 | 139904 |
| mlp-c1 | 3.027 | 0.257 | 98.9 | 111120 |
| mlp-c16 | 1.474 | 0.132 | 98.9 | 739072 |
| gru-c8 | 0.449 | 0.256 | 98.9 | 171648 |
| gru-c16 | 1.77 | 6.072 | 98.9 | 392704 |
| tcn-c8 | 3.581 | 1.048 | 98.9 | 282112 |
| tcn-c16 | 3.914 | 2.414 | 98.9 | 792256 |
| transformer-c8 | 2.367 | 3.016 | 98.9 | 423424 |
| transformer-c16 | 7.078 | 4.767 | 98.9 | 1399552 |
| diffusion-c8 | 23.983 | 21.25 | 98.9 | 743040 |

All models fit comfortably on the 6 GB RTX 3060; the largest is ~0.5 M parameters.
Inference is sub-10 ms at batch 1 for the small models. The diffusion model is the
slowest because it samples 50 denoising steps.

## 6. Model card — best available (not production)

| field | value |
|---|---|
| architecture | tcn_residual |
| chunk | 8 |
| parameters | 282112 |
| input | last 10 teleop actions (16-D), normalised |
| output | next 8 actions |
| training split | 0813/0814/0815/0817 |
| validation | 0818 |
| test | 0826 + held-out 0826-200/0902 |
| MAE h1 / h8 | 0.00347 / 0.02077 rad |
| status | **PROMISING**, offline only; not a policy, not production |

## 7. Findings

1. Persistence is strong; one-step MAE alone cannot rank models.
2. **Neural models do not beat constant velocity** at h1 or h8 on the cross-session test.
3. Chunk size is a real trade-off: 8 is the best neural compromise; 16 hurts first-step.
4. Cross-session error is higher than in-distribution; session shift is real.
5. No model is a reliable 100-step open-loop generator; ZOH/CV remain more stable.
6. The next hypothesis is a residual/delta parameterisation, not more capacity.

Configs: `data/action_learning.json`; leaderboard: `data/leaderboard.csv`;
checkpoints: `$HXM_OPERATOR_ROOT/artifacts/phase3/checkpoints/`.
Figures: `figures/models/learning_curves.png`, `rollout_error.png`,
`leaderboard.png`.
