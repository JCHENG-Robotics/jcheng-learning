# Model leaderboard — cross-session action prediction

> Offline action-sequence models on the 16-D teleop command target. Test session
> `0826` was never seen in training. Primary ranking: MAE at horizon 8. A
> chunk-1 model is ranked separately because it has no horizon-8 prediction.

## Protocol

- Train: `0813/0814/0815/0817` (269 episodes), validation `0818` (102),
  test `0826` (181), extra held-out `0826-200` and `0902`.
- Input: past 10 actions; output: next action or an 8/16-step chunk.
- Normalisation from the train sessions only.
- No visual input in this table; see `VISUAL_DATASET_RECOVERY.md` for ACT.

## Leaderboard

| rank | model | chunk | params | MAE h1 | MAE h8 | moving MAE | left | right | gripper | continuity |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | cv | 8 | 0 | 0.00133 | 0.01774 | n/a | 0.00916 | 0.00998 | 0.00292 | 0.00366 |
| 2 | tcn_residual | 8 | 282112 | 0.00347 | 0.02077 | n/a | 0.01200 | 0.01206 | 0.00941 | 0.00474 |
| 3 | tcn | 8 | 282112 | 0.00559 | 0.02170 | 0.0204 | 0.01255 | 0.01280 | 0.01231 | 0.00750 |
| 4 | transformer | 8 | 423424 | 0.00553 | 0.02432 | 0.0289 | 0.01470 | 0.01421 | 0.01288 | 0.00694 |
| 5 | mlp | 8 | 139904 | 0.00809 | 0.02604 | 0.0290 | 0.01656 | 0.01629 | 0.01616 | 0.00899 |
| 6 | gru | 8 | 171648 | 0.00977 | 0.02659 | 0.0277 | 0.01675 | 0.01735 | 0.01530 | 0.01197 |
| 7 | zoh | 8 | 0 | 0.00368 | 0.02890 | n/a | 0.01550 | 0.01875 | 0.01092 | 0.00000 |
| 8 | tcn | 16 | 792256 | 0.01037 | 0.04730 | 0.0395 | 0.02572 | 0.02610 | 0.02456 | 0.01174 |
| 9 | transformer | 16 | 1399552 | 0.00734 | 0.04928 | 0.0521 | 0.02797 | 0.02722 | 0.02198 | 0.00828 |
| 10 | gru | 16 | 392704 | 0.01435 | 0.05154 | 0.0483 | 0.03122 | 0.03044 | 0.02730 | 0.01610 |
| 11 | mlp | 16 | 739072 | 0.01259 | 0.05318 | 0.0527 | 0.03098 | 0.03151 | 0.02720 | 0.01298 |
| 12 | diffusion | 8 | 743040 | 0.05072 | 0.10993 | 0.0573 | 0.06816 | 0.07383 | 0.14148 | 0.05028 |
| 13 | mean | 8 | 0 | 0.25512 | 0.25530 | n/a | 0.24872 | 0.24772 | 0.30412 | 0.25510 |
| 14 | mlp | 1 | 111120 | 0.00603 | 0.00603 | 0.0101 | 0.00632 | 0.00578 | 0.00589 | 0.00625 |

## Baselines

| baseline | MAE h1 | MAE h8 | note |
|---|---|---|---|
| constant velocity | **0.00133** | **0.01774** | best at both horizons |
| zero-order hold | 0.00368 | 0.02890 | stable but lags |
| ridge (linear history) | **0.00228** | n/a | best one-step overall |
| mean action | 0.25512 | 0.25530 | no persistence |

**The constant-velocity baseline beats every neural model at horizon 8 on this
cross-session protocol.** The neural sweep therefore does not support a claim
that learned sequence models add value on this corpus at this data scale. The
best learned model is the residual TCN-c8 (MAE h1 0.00347, h8 0.02077), still
behind CV (0.00133 / 0.01774).

## Autoregressive rollout

| model | h10 | h50 | h100 | continuity |
|---|---|---|---|---|
| baseline_zoh | 0.0337 | 0.1952 | 0.2804 | 0.0000 |
| baseline_cv | 0.0231 | 0.2142 | 0.3437 | 0.0017 |
| tcn-c8 | 0.1358 | 0.3410 | 0.3145 | 0.0703 |

At 100 open-loop steps, ZOH (0.280) and CV (0.344) remain more stable than the
neural rollout tested (1.545 for the chunk-1 MLP). No model is a reliable
long-horizon generator.

## Best candidate model card

| field | value |
|---|---|
| name | tcn_residual (best learned by h8) |
| input | 10 × 16 teleop actions, normalised |
| output | 8 × 16 actions |
| parameters | 282112 |
| training | 12 epochs, AdamW, cosine schedule |
| test MAE h1 / h8 | 0.00347 / 0.02077 rad |
| status | **PROMISING as a baseline, REJECTED as a superiority claim** |
| not claimed | closed-loop policy, task success, physical joint accuracy |

Checkpoints: `$HXM_OPERATOR_ROOT/artifacts/phase3/checkpoints/`.
Configs: `$HXM_OPERATOR_ROOT/artifacts/phase3/training_configs/`.
