# HXM-E03 — visual policy learning report

> Offline only. ACT predicts the teleoperated command target; this is not
> physical control accuracy or task success. The corpus state is a command
> cache. No real robot, no DDS, no external upload.

## 1. Protocol

| item | value |
|---|---|
| training session | `0826-200` episodes 0–179 (internal 10% validation) |
| in-distribution test | `0826-200` episodes 180–199 |
| cross-session test | `0902` episodes 0–19 |
| cameras | front, wrist_left, wrist_right (640×480 AV1) |
| action | 16-D absolute command target; chunk 8 |
| model | ACT, ResNet-18 backbone, 52 M parameters, 3.1 GB at batch 4 |
| training | extended run (up to 12,000 steps), batch 4, lr 1e-5 |

The split is episode-held-out; `180–199` are not in the ACT training config.

## 2. No-vision controls

Same split, no images. `state_only_mlp` uses the current command cache;
`action_history_mlp` uses the past 10 actions. Both output an 8-step chunk.

| model | test MAE | cross-session MAE | test h8 | cross h8 |
|---|---|---|---|---|
| state-only MLP | 0.03068 | 0.02434 | 0.03793 | 0.02979 |
| action-history MLP | **0.01370** | **0.01187** | **0.01866** | **0.01621** |
| ACT 2500-step reference (34 episodes, different split) | 0.0742 | 0.0941 | not evaluated | not evaluated |

The action-history model is the strongest no-vision control. The command cache is
also highly informative; a visual policy must beat both, not just a mean action.

## 3. ACT extended run (3000-step checkpoint)

The extended run is the E03 attempt to move beyond the underfit 2500-step
baseline. The eval loss fell from 0.396 at step 1,000 to 0.273 at step 2,000.
The run was stopped at the 3,000-step checkpoint (loss still decreasing); it is
**not converged** and is a budget-limited datapoint, not a policy.

| split | samples | ACT | state-copy | ZOH | CV |
|---|---|---|---|---|---|
| in-distribution 180–199 | 136 | 0.06307 | 0.02584 | 0.00269 | 0.00099 |
| cross-session 0902 0–19 | 125 | 0.06050 | 0.02389 | 0.00208 | 0.00087 |

ACT improves over the 2500-step baseline (0.074/0.094) but remains far behind
every no-vision baseline. The command cache nearly determines the next action;
visual input does not show a measurable advantage in this protocol.

## 4. Left/right data distribution

| dataset | episodes | mean left motion | mean right motion | left gripper used | right gripper used | left-dominant fraction |
|---|---|---|---|---|---|---|
| 0813 | 123 | 0.240 | 0.289 | yes | yes | 0.17 |
| 0814 | 17 | 0.282 | 0.287 | yes | yes | 0.47 |
| 0815 | 100 | 0.325 | 0.331 | yes | yes | 0.45 |
| 0817 | 29 | 0.353 | 0.354 | yes | yes | 0.52 |
| 0818 | 102 | 0.432 | 0.317 | **no** | yes | 0.99 |
| 0826 | 181 | 0.370 | 0.416 | **no** | yes | 0.22 |
| 0826-200 | 200 | 0.324 | 0.328 | **no** | yes | 0.43 |
| 0902 | 226 | 0.348 | 0.352 | **no** | yes | 0.37 |

The visual policy is trained on a right-gripper-only session, but both arms move.
The left arm is a moving support, not a second grasp. A model that ignores the
left arm's motion may still fit the right-arm action; a dual-arm policy claim is
not supported by this corpus.

## 5. Findings

1. The no-vision controls are strong; the command cache and action history carry
   most of the next-step signal.
2. Both the 2500-step and 3000-step ACT checkpoints are underfit and worse than
   both controls; the trend is improving but still far from the command-cache
   baselines.
3. The 3,000-step ACT result (0.063 in-dist / 0.060 cross) loses to state-copy
   (0.026/0.024), ZOH and CV; no visual win is claimed.
4. No task-success claim is possible: the corpus has `outcome=unknown` and no
   closed-loop protocol.
5. SmolVLA was not attempted (6 GB VRAM, no closed-loop protocol); this is a
   **DEFER**, not a negative result.

## 6. Artifacts

- `no_vision_controls.json`
- full ACT checkpoint: `$HXM_OPERATOR_ROOT/artifacts/phase4/act-0826-full/`
- full ACT eval: `act_full_eval.json`
- training log: operator-side `logs/act-full.log`
