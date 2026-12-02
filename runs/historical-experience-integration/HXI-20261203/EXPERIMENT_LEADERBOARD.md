# Experiment leaderboard — HXI-20261203

## HXM-E02 residual action learning (cross-session, test 0826)

_pending_

CV baseline at h8 = **0.01774**, h16 = **0.04696**. The residual models do not beat
constant velocity at any horizon.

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
