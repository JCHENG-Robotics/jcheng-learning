# Experiment leaderboard — HXI-20261203

## HXM-E02 residual action learning (cross-session, test 0826)

| model | chunk | seeds | h8 mean±std | h16 mean±std | h32 mean±std |
|---|---|---|---|---|---|
| residual_mlp | 8 | 3 | 0.02264±0.00009 | – | – |
| residual_mlp | 16 | 3 | 0.02483±0.00013 | 0.05125±0.00059 | – |
| residual_mlp | 32 | 3 | 0.02953±0.00203 | 0.05706±0.00241 | 0.10528±0.00193 |
| residual_tcn | 8 | 3 | 0.02066±0.00020 | – | – |
| residual_tcn | 16 | 3 | 0.02446±0.00108 | 0.04930±0.00134 | – |
| residual_tcn | 32 | 3 | 0.02870±0.00027 | 0.05392±0.00024 | 0.09855±0.00088 |

CV baseline: h8 **0.01774**, h16 **0.04696**, h32 **0.11456**. Residual models
lose at h8/h16; the c32 TCN wins teacher-forced h32 (0.0987 vs 0.1146) but its
autoregressive rollout is worse (h32 0.198, h100 0.513). The win is
horizon-specific and does not survive feedback.

## HXM-E03 visual policy controls

| model | test MAE | cross-session MAE | test h8 | cross h8 |
|---|---|---|---|---|
| state_only_mlp | 0.030676474794745445 | 0.024339256808161736 | 0.03793000057339668 | 0.029789999127388 |
| action_history_mlp | 0.013697601854801178 | 0.011865428648889065 | 0.01865999959409237 | 0.016209999099373817 |

ACT full-session result is recorded separately when the 12k-step run finishes.
The no-vision controls are state-only (current command cache) and action-history.

## HXM-E04 SE(3) retarget

| metric | value |
|---|---|
| median position error | 0.001 m |
| median orientation error | 13.3 deg |
| pose success (<5 mm, <2 deg) | 0.8% |
| velocity violation frames | 7 |

## HXM-20261202 model leaderboard (reference)

See `runs/historical-experience-mining/HXM-20261202/MODEL_LEADERBOARD.md`.
The reference ranking is CV first at h8; residual TCN is the best learned model.
