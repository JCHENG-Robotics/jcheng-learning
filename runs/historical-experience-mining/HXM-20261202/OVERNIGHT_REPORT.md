# Overnight report — Historical Experience Mining 01

**Run ID:** `HXM-20261202` · **Date:** 2026-12-02 · **Status:** offline, local-only
**Scope:** JCR-MMR-002 legacy dual-arm corpus → reusable experience assets for the JCHENG
ecosystem. No real-robot motion, no DDS, no external upload.

## 1. Executive summary

The 2026-08/09 JCR-MMR-002 corpus is real, complete and much richer than the initial
figures suggested: **8 datasets, 978 episodes, 565,253 frames, 6.28 h of teleop,
19.25 h of 640x480 AV1 video across 3 cameras (30 GB)**. All counts re-verify
against the native SHA manifest; there are no NaN, duplicate-frame or envelope
violations. The raw LeRobot v3 exports already contain the full visual corpus and
load directly in LeRobot, so the previously assumed 30–40 h PNG materialisation
is unnecessary.

The most consequential data finding is structural: **no episode closes both
grippers**. 130 episodes use the left gripper, 848 the right, 0 use both. Early
sessions alternate arms; from 0818 onward the left gripper is exactly zero. The
corpus is single-grasp, dual-motion — not dual-grasp.

The strongest technical results are:

- a stable **24-primitive candidate vocabulary** with a clear pick-and-transport
  transition grammar (right grasp-like → transport 0.65);
- a verified **runtime compatibility gap**: raw 25 Hz teleop steps exceed the
  0.08 rad start-distance rule (7/8 probed episodes) and the arbiter defaults to
  20 commands/s (25 Hz is 25% over);
- a **rate-limited frame is soft**: `finish()` can report COMPLETED after a
  dropped frame — a concrete terminal-semantics defect candidate;
- **JCR-MMR-002 is model-consistent with dual AR5**, and a 180-degree base-frame
  alignment turns a 23.7 cm PiPER IK failure into sub-millimetre position
  tracking (model-to-model, position-only);
- **one-step action prediction is dominated by persistence** (ridge 0.0023 rad),
  and constant velocity (h8 0.0177) beats every neural model at horizon 8; the
  neural-superiority hypothesis is **REJECTED** on this protocol.

Action learning is **PROMISING, not solved**: the best learned model by
horizon-8 error is tcn_residual (chunk 8),
MAE h1 0.00347 / h8 0.02077 rad, still
behind the constant-velocity baseline. ACT is underfit: in-distribution MAE 0.0742 rad vs state-copy 0.0164 / ZOH 0.0025 / CV 0.0010; cross-session 0.0941 vs state-copy 0.0145 / ZOH 0.0022 / CV 0.0008.

Nothing here is production-ready. Every kinematic statement is derived from the
teleop command target, not from a measured joint state.

## 2. Data asset — actual scale

| asset | actual |
|---|---|
| datasets / episodes / frames | 8 / **978** / **565,253** |
| teleop duration | 6.28 h @25 Hz |
| action/state | 16-D absolute joint targets (7+1 per arm) |
| cameras / video | 3 × 640x480 @25 fps, **155 files, 19.25 h, 30.0 GB** |
| task labels | 7 (generic dual-arm + Coca-Cola / Sprite / BE WTR / lemon tea shelf picks) |
| exact duplicate actions | 0 |
| near-duplicate pairs (DTW p1) | 4 (adjacent retries) |
| episodes with any 25 Hz step >0.08 rad | 88.7% |
| dual-gripper episodes | **0** |

Full detail: [DATASET_AUDIT.md](DATASET_AUDIT.md). Figures:
`figures/data/episode_lengths.png`, `task_distribution.png`, `timing.png`.

## 3. Completed experiments

| ID | experiment | result |
|---|---|---|
| E00 | corpus audit and integrity | 8/8 datasets pass; counts match native manifest; 155/155 video headers decode |
| E01 | motion statistics, embeddings, anomalies | 565,253 frames profiled; 20 anomalies (2%); 4 near-duplicate pairs; bimanual r median 0.54 |
| E02 | primitive discovery | 10,527 segments, 24 clusters, stability ARI 0.859 |
| E03 | action-sequence sweep | 4 baselines + 11 learned runs (incl. residual TCN); cross-session protocol; leaderboard |
| E05 | runtime stress | 15,388-frame nominal replay; lease/stop/stale/session terminals; 5 findings |
| E06 | cross-embodiment FK | AR5L/R + PiPER URDF; workspace, joint limits, IK |
| E07 | frame-alignment refinement | 180° yaw; 23.7 cm → 0.027 mm median position error |
| E08 | visual recovery | 30 GB video verified and LeRobot-loadable; ACT baseline |

## 4. State at report time

- ACT training on 34 episodes of `0826-200` (2500 steps, batch 4, chunk 8,
  52 M parameters, 3.1 GB VRAM) is complete; held-out and cross-session
  evaluation is in `data/act_eval.json`. The checkpoint is underfit and does not
  beat state-copy/ZOH/CV, so visual contribution is **INCONCLUSIVE**.
- The registry is the authoritative status record; this report is regenerated
  from the artifacts.

## 5. Failed experiments and root causes

| experiment | failure | root cause | disposition |
|---|---|---|---|
| Phase 3 TCN (first run) | shape mismatch at residual add | causal-conv padding doubled the length | fixed; rerun completed |
| Phase 3 MLP (first run) | input 160 vs 16 | model built for per-step dim | fixed; rerun completed |
| Phase 3 kNN baseline | 0.283 rad MAE | retrieved absolute poses from different scenes | replaced with pose-corrected retrieval |
| Phase 6 naive IK | 23.7 cm median error | AR5/PiPER base frames differ by 180° yaw | E07 solved it on held-out episodes |
| ACT batch 8 | CUDA OOM (4.96 GB) | 52 M params + 3 cameras on 6 GB | batch 4; 3.1 GB, stable |
| Phase 3 chunk-16 | worse h1 and h8 | MSE over a long chunk dilutes the first step | retained as a negative result |

No failure is hidden; each has a saved config or a minimal reproduction in the
phase artifacts.

## 6. Model leaderboard

Cross-session test (`0826`), ranking by MAE at horizon 8:

| rank | model | chunk | MAE h1 | MAE h8 | moving MAE | continuity |
|---|---|---|---|---|---|---|
| 1 | cv | 8 | 0.00133 | 0.01774 | n/a | 0.00366 |
| 2 | tcn_residual | 8 | 0.00347 | 0.02077 | n/a | 0.00474 |
| 3 | tcn | 8 | 0.00559 | 0.02170 | 0.0204 | 0.00750 |
| 4 | transformer | 8 | 0.00553 | 0.02432 | 0.0289 | 0.00694 |
| 5 | mlp | 8 | 0.00809 | 0.02604 | 0.0290 | 0.00899 |
| 6 | gru | 8 | 0.00977 | 0.02659 | 0.0277 | 0.01197 |
| 7 | zoh | 8 | 0.00368 | 0.02890 | n/a | 0.00000 |
| 8 | tcn | 16 | 0.01037 | 0.04730 | 0.0395 | 0.01174 |
| 9 | transformer | 16 | 0.00734 | 0.04928 | 0.0521 | 0.00828 |
| 10 | gru | 16 | 0.01435 | 0.05154 | 0.0483 | 0.01610 |

Baselines: ridge h1 **0.0023 rad**, CV h1 **0.00133** / h8 **0.01774**,
ZOH h1 0.00368 / h8 0.02890, mean 0.255. Neural models do not beat ridge at one
step, and constant velocity remains best at horizon 8; the neural-superiority
hypothesis is rejected at this data scale.
Full table: [ACTION_LEARNING_REPORT.md](ACTION_LEARNING_REPORT.md),
`data/leaderboard.csv`.

## 7. Most important technical findings

1. **Truth boundary (F04).** `state` is a command cache. No physical accuracy,
   dynamics or task-success claim can be made from this corpus.
2. **Single-grasp corpus (F02).** 0 dual-gripper episodes; 130 left / 848 right.
3. **Primitive grammar (F06).** Right grasp-like → transport 0.65; left release
   → right free-space 0.51; the vocabulary drifts across sessions (F07).
4. **Runtime pacing contract (F09).** 25 Hz raw steps violate 0.08 rad; default
   cap is 20 commands/s. A producer must interpolate and pace.
5. **Soft rate limit (F10).** A dropped frame can still end in COMPLETED.
6. **Frame alignment (F14).** The PiPER IK failure was a 180° base-frame
   convention, not reach; position-only retarget then tracks to <0.03 mm.
7. **Persistence/CV dominate learned models (F08).** Constant velocity is best at
   h1 and h8; rank at horizon 8 and report the negative result.

## 8. Motion skill discovery

24 candidate primitives (neutral IDs, low-confidence semantic tags only):

| ID | instances | mean duration | arm | gripper | tag |
|---|---|---|---|---|---|
| MP-001 | 1240 | 3.79 s | right | static | free-space transport-like (no gripper event, sustained travel) |
| MP-002 | 1087 | 0.49 s | left | open | release-like (gripper opens with little arm travel) |
| MP-003 | 1077 | 0.48 s | right | close | grasp-like (gripper closes with little arm travel) |
| MP-004 | 914 | 1.47 s | both | static | free-space transport-like (no gripper event, sustained travel) |
| MP-005 | 767 | 2.21 s | right | close | - |
| MP-006 | 614 | 3.93 s | right | open | - |
| MP-007 | 599 | 1.75 s | both | static | free-space transport-like (no gripper event, sustained travel) |
| MP-008 | 430 | 2.86 s | left | static | free-space transport-like (no gripper event, sustained travel) |
| MP-009 | 346 | 1.92 s | both | static | free-space transport-like (no gripper event, sustained travel) |
| MP-010 | 324 | 3.86 s | right | open | - |

The library is **candidate-only**. The transition matrix is the stronger asset:
`data/motion_primitive_library.json`, `data/segments.parquet`,
[Explanation](MOTION_PRIMITIVE_DISCOVERY.md).

## 9. System runtime defects and regression tests

Harness: `MockStack` + `MotionArbiter` + `MockStreamingBridge` +
`StreamingSession` + `RefillEnvelope`. No ROS, no DDS, no hardware.

| ID | severity | finding | evidence |
|---|---|---|---|
| F5-01 | high | raw 25 Hz frames exceed 0.08 rad; 7/8 probed episodes | `data/runtime_stress.json` |
| F5-04 | high | default 20 commands/s cap; 25/50/100 Hz rate-limited | same |
| F5-05 | high | rate-limited frame is soft; `finish()` can report COMPLETED | same |
| F5-02 | medium | `stream()` has no idempotency admission | same |
| F5-03 | low | no frame-order enforcement | same |

Lease expiry/revoke, operator stop, stale state, session underrun/hold/fault all
behave correctly. Proposed fixes are not applied; they need a system design
decision and red/green tests. Full detail: [RUNTIME_STRESS_REPORT.md](RUNTIME_STRESS_REPORT.md).

## 10. Cross-embodiment feasibility

JCR-MMR-002 is model-consistent with dual AR5 (7 joints/arm, observed actions inside the
official AR5 envelopes), but the physical identity, signs and zero offsets are
unverified. AR5R model TCP reaches 88% inside the PiPER X model bbox. Raw joint
mapping fails: JCR-MMR-002 right j3 is 100% outside PiPER limits and j4 40% outside.

Naive relative-motion IK: 23.7 cm median error. A 180° base-yaw alignment fitted
on one episode and evaluated on six held-out episodes: **0.027 mm median,
100% <5 mm**, position-only. This is a frame-convention result, not a calibrated
transfer. Orientation, absolute pose, gripper and the 7th joint remain blocked.
Full detail: [CROSS_EMBODIMENT_FEASIBILITY.md](CROSS_EMBODIMENT_FEASIBILITY.md).

## 11. GPU / CPU / disk usage

| resource | usage |
|---|---|
| GPU | RTX 3060 Laptop 6 GB; Phase 3 models <0.5 M params (<1 GB); ACT 52 M params, 3.1 GB at batch 4; peak observed 4.3 GB |
| CPU | 16 vCPU; data audit/analysis single-process; primitive PELT/UMAP ~3 min |
| RAM | analysis peak ~0.5 GB; long-run harness 137 MB |
| disk | 30 GB raw video read-only; ~0.5 GB derived cache; checkpoints ~0.5 GB |
| wall time | audit + analysis + primitive ~25 min; action sweep ~40 min; ACT ~25 min (overlapped) |

## 12. Checkpoints and artifact paths

- Repository: `runs/historical-experience-mining/HXM-20261202/`
- Operator-side: `$HXM_OPERATOR_ROOT/artifacts/phase3/checkpoints/`,
  `$HXM_OPERATOR_ROOT/artifacts/phase3-residual/residual_tcn.pt`,
  `$HXM_OPERATOR_ROOT/artifacts/phase4/act-0826-40ep/checkpoints/`,
  `$HXM_OPERATOR_ROOT/cache/jcr-mmr-002/`
- Full inventory and hashes: `artifacts_manifest.json`
- Structured registry: `data/experiment_registry.json`
- Structured findings: `data/findings.json`

No checkpoint or dataset is in git.

## 13. Reproducible commands

```bash
# corpus cache (read-only raw input)
python scripts/build_cache.py \
  --raw-root "$HXM_RAW_ROOT" --out "$HXM_OPERATOR_ROOT/cache/jcr-mmr-002"

# phase 0/1/2
python scripts/phase0_audit.py --cache "$HXM_OPERATOR_ROOT/cache/jcr-mmr-002" ...
python scripts/phase1_motion.py --cache ... --out ...
python scripts/phase2_primitives.py --cache ... --out ...

# phase 3 (train + eval)
python scripts/phase3_learning.py --cache ... --out ... --epochs 12
python scripts/phase3_eval.py --cache ... --run ... --out ...

# phase 5
PYTHONPATH=<system-core>:<learning-src> python scripts/phase5_runtime.py ...

# phase 6
python scripts/phase6_transfer.py ... --ar5l ... --ar5r ... --piper ...
python scripts/phase6b_retarget_refine.py ...

# report
python scripts/phase7_report.py
```

The exact arguments are in `scripts/` and in each phase JSON.

## 14. Ecosystem absorption recommendations

| item | recommendation | why |
|---|---|---|
| corpus inventory + truth class + visual reality | **Adopt** | verified, hash-pinned, no new code |
| raw LeRobot visual loading path | **Adopt** | avoids 30–40 h PNG work |
| runtime regression corpus (25 Hz steps, lease/stop/stale) | **Adopt into test fixtures** | real historical motion, no device |
| primitive library | **Incubate** | candidate-only, low silhouette, session drift |
| action models / ACT | **Incubate** | promising offline, not converged, no closed loop |
| PiPER retargeting | **Incubate** | frame-convention result, no calibration |
| raw 25 Hz direct replay / raw joint mapping | **Reject** | violates the 0.08 rad rule / 100% j3 mismatch |
| any production skill or motion claim | **Defer** | no authorization, no measured state |

## 15. Next-phase priorities

1. Decide the runtime soft-rate-limit semantics and add red/green regression tests.
2. Re-train action models with a residual target and judge at horizon 8/rollout.
3. Converge ACT on the full `0826-200` session and keep the cross-session protocol.
4. Re-estimate primitives per session cohort and validate the grammar held-out.
5. Measure AR5 signs/zeros/cell frame before any retargeting claim.
6. Keep every artifact local; no data or weights leave the workstation.

See [NEXT_ACTIONS.md](NEXT_ACTIONS.md) and the interactive
[dashboard.html](dashboard.html).
