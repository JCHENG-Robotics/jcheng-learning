# Motion intelligence — JCR-MMR-002 corpus

> Derived from the teleop command target. Velocity/acceleration/jerk are finite
> differences of the command, not measured dynamics.

## 1. Corpus-level distribution

| metric | value |
|---|---|
| episodes / frames / hours | 978 / 565,253 / 6.281 |
| action p95 / p99 / max (all dims) | 0.396 / 1.168 / 5.527 rad/s |
| acceleration p95 / p99 / max | 3.441 / 6.866 / 115.300 rad/s² |
| jerk p95 / p99 / max | 132.8 / 244.6 / 5326.4 rad/s³ |
| rest frames (speed <0.02) | median 9.7% |
| moving frames (speed >0.1) | median 77.1% |
| bimanual speed correlation | median 0.539 (p10–p90 0.265–0.707) |
| both arms moving | 44.9% of frames |

The high jerk tail is dominated by the 0813 source gaps and by fast teleop
direction changes; it is a command-stream property, not a measured mechanical
jerk. The global per-dimension envelope is inside the learning profile for all
565,253 rows.

## 2. Per-dataset behaviour

| dataset | eps | duration | median bimanual r | both-moving | L closes | R closes | speed p95 mean | jerk RMS median |
|---|---|---|---|---|---|---|---|---|
| jcr-mmr-002-20260812-dualarm-123 | 123 | 0.947 h | 0.248 | 0.492 | 124 | 122 | 1.262 | 66.6 |
| jcr-mmr-002-20260814-coke-17 | 17 | 0.135 h | 0.389 | 0.323 | 16 | 18 | 1.715 | 64.4 |
| jcr-mmr-002-20260815-dualarm-117 | 100 | 0.753 h | 0.602 | 0.457 | 90 | 110 | 1.852 | 63.4 |
| jcr-mmr-002-20260817-coke-29 | 29 | 0.198 h | 0.504 | 0.389 | 32 | 31 | 1.903 | 68.0 |
| jcr-mmr-002-20260818-coke-sprite-102 | 102 | 0.577 h | 0.345 | 0.590 | 0 | 102 | 1.909 | 71.8 |
| jcr-mmr-002-20260819-0826-cumulative-181 | 181 | 0.964 h | 0.587 | 0.483 | 0 | 181 | 2.108 | 68.9 |
| jcr-mmr-002-20260827-0828-bewtr-200 | 200 | 1.348 h | 0.550 | 0.378 | 0 | 200 | 1.961 | 66.0 |
| jcr-mmr-002-20260827-0831-cumulative-226 | 226 | 1.357 h | 0.607 | 0.410 | 0 | 226 | 1.964 | 65.8 |

## 3. Per-dimension range and rate

| dim | action P1..P99 | envelope used | |v| p95 | |a| p95 |
|---|---|---|---|---|
| left_joint1 | 1.050..2.560 | 65.6% | 0.523 | 3.29 |
| left_joint2 | 0.778..1.584 | 61.0% | 0.222 | 2.84 |
| left_joint3 | -1.968..-0.505 | 77.8% | 0.419 | 3.94 |
| left_joint4 | -0.087..2.143 | 82.2% | 1.291 | 5.01 |
| left_joint5 | -0.651..0.143 | 78.8% | 0.248 | 3.03 |
| left_joint6 | -0.185..0.360 | 76.0% | 0.135 | 2.20 |
| left_joint7 | -0.766..0.284 | 73.0% | 0.302 | 3.27 |
| left_gripper | 0.000..1.000 | 100.0% | 0.000 | 0.00 |
| right_joint1 | -2.399..-0.916 | 76.1% | 0.499 | 3.39 |
| right_joint2 | 1.101..1.718 | 70.4% | 0.217 | 3.28 |
| right_joint3 | 0.539..2.165 | 81.6% | 0.297 | 3.65 |
| right_joint4 | -0.047..1.988 | 78.9% | 0.958 | 4.77 |
| right_joint5 | -0.182..0.545 | 74.3% | 0.215 | 3.27 |
| right_joint6 | -0.253..0.646 | 74.4% | 0.396 | 4.12 |
| right_joint7 | -0.585..1.096 | 83.1% | 0.269 | 3.25 |
| right_gripper | 0.000..1.000 | 100.0% | 1.135 | 2.27 |

The 7th joint is a real degree of freedom: it carries
**0.61** left-right
correlation between joint-4 pairs and a non-trivial share of path length; dropping
it for a 6-DoF target loses motion (see the transfer report).

## 4. Bimanual structure

The left/right velocity correlation matrix (within-episode z-scored) has its
strongest coupling between **left joint 4 and right joint 4 (r=0.61)**, with a
negative coupling between left j1 and right j1 (r=-0.37). This is consistent with
a shared transport posture and mirrored shoulder motion, not with two independent
arms. The median per-episode arm-speed correlation is **0.54**, and both arms move
together in **45%** of frames. No episode closes both grippers, so this is
coordination of motion, not dual-grasp coordination.

## 5. Anomalies

IsolationForest flagged **20 episodes** (2%). The top cases are
dominated by the 0813 source gaps and high peak speed:

| episode | score | reasons | frames |
|---|---|---|---|
| jcr-mmr-002-20260812-dualarm-123/ep_0051 | 0.5981 | 48 source gaps >100ms, high jerk, high peak speed | 515 |
| jcr-mmr-002-20260817-coke-29/ep_0026 | 0.5964 | multivariate outlier | 528 |
| jcr-mmr-002-20260812-dualarm-123/ep_0034 | 0.5953 | 44 source gaps >100ms, high jerk, high peak speed | 461 |
| jcr-mmr-002-20260817-coke-29/ep_0016 | 0.5931 | multivariate outlier | 878 |
| jcr-mmr-002-20260812-dualarm-123/ep_0039 | 0.5926 | 35 source gaps >100ms, high jerk, high peak speed | 415 |
| jcr-mmr-002-20260817-coke-29/ep_0023 | 0.5918 | multivariate outlier | 849 |
| jcr-mmr-002-20260812-dualarm-123/ep_0026 | 0.5863 | 47 source gaps >100ms, high jerk | 476 |
| jcr-mmr-002-20260812-dualarm-123/ep_0121 | 0.5837 | 59 source gaps >100ms, high jerk, high peak speed | 647 |

The full list is in `data/anomalies.json`; no episode was deleted.

## 6. Redundancy and leakage

- Exact duplicate action sequences: **0**.
- Near-duplicate pairs at the DTW p1 threshold: **4**, all
  adjacent retries inside one session (`0826` ep 54/55, `0826-200` ep 48/49, `0902`
  ep 192/193, and one cross-episode pair).
- Implication: random frame-level splits leak through retries; episode/session
  splits are mandatory. The Phase 3 protocol uses whole sessions.

## 7. Embedding and method choice

96-point resampled action trajectories, per-dimension z-scored. PCA keeps
**20.4%** in PC1 and
**32.7%** in PC1+PC2; the 2-D PCA
and t-SNE views both separate sessions more strongly than tasks. PCA
trustworthiness 0.885 vs t-SNE
0.885; t-SNE is used only for local
inspection, PCA for the quantitative variance statement.

Figures: `figures/motion/action_distributions.png`, `joint_range_heatmap.png`,
`bimanual_correlation.png`, `motion_ccdf.png`, `episode_scatter.png`,
`trajectory_embedding.png`, `gripper_usage.png`, `anomaly_scores.png`.
