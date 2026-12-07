# Historical Experience Utilization 01 — HXE-20261203

> Offline only. No real-robot motion, no DDS hardware path and no external upload.
> Four prior PRs were already merged with green gates; this run did not repeat them.

## 1. Admission preflight

| PR | state | gate |
|---|---|---|
| learning #27 pipeline + HXM evidence | **merged** | learning-gate success |
| system #139 F5-05 terminal | **merged** | m1/m4/m5/m6 success (some m5/m3 checks still running at query time) |
| ops #28 HXM review | **merged** | ops/engineering-gate success |
| benchmark #8 JCR-MMR-002 suite proposal | **merged** | benchmark-gate success |
| research #31 report | **open** | research-gate success |

New HXE PRs: system #140 (regression harness), system #141 (PiPER offset/status),
learning #28 (this run).

## 2. Task A — cross-dataset pipeline

| item | PiPER X | JCR-MMR-002 0826 |
|---|---|---|
| episodes / frames | 51 / 25541 | 181 / 86791 |
| DoF | 6 | 16 |
| truth | measured | commanded |
| frame interval | 0.0333 s | 0.0400 s |
| segments/episode | 19.10 | 17.93 |
| normalised speed p95 | 0.6467 | 0.4171 |
| candidate primitives | 8 | 8 |

**ADOPT:** the same pipeline ran on both sources with no schema change. The
differences are device semantics (measured vs commanded, metric vs normalized
gripper, camera keys), not pipeline incompatibility. One generic camera-audit
bug was fixed.

## 3. Task B — historical regression

| level | episodes | all nominal COMPLETED | wall |
|---|---|---|---|
| smoke | 1 | True | 0.192 s |
| regression | 8 | True | 1.411 s |
| full | 32 | True | 5.476 s |

| session | nominal | rate-limit frame | operator stop |
|---|---|---|---|
| jcr-mmr-002-20260812-dualarm-123 | COMPLETED | RATE_LIMITED | SAFETY_STOP_LATCHED |
| jcr-mmr-002-20260814-coke-17 | COMPLETED | RATE_LIMITED | SAFETY_STOP_LATCHED |
| jcr-mmr-002-20260815-dualarm-117 | COMPLETED | RATE_LIMITED | SAFETY_STOP_LATCHED |
| jcr-mmr-002-20260817-coke-29 | COMPLETED | RATE_LIMITED | SAFETY_STOP_LATCHED |
| jcr-mmr-002-20260818-coke-sprite-102 | COMPLETED | RATE_LIMITED | SAFETY_STOP_LATCHED |
| jcr-mmr-002-20260819-0826-cumulative-181 | COMPLETED | RATE_LIMITED | SAFETY_STOP_LATCHED |
| jcr-mmr-002-20260827-0828-bewtr-200 | COMPLETED | RATE_LIMITED | SAFETY_STOP_LATCHED |
| jcr-mmr-002-20260827-0831-cumulative-226 | COMPLETED | RATE_LIMITED | SAFETY_STOP_LATCHED |

The harness covers rate limit, duplicate key, out-of-order, stale state, lease
expiry/revoke, operator stop and terminal semantics. It is evidence, not a
mandatory gate.

## 4. Task C — when does vision matter?

Protocol was frozen before training: object semantics (BE WTR/Coca-Cola/Sprite,
stratified episode holdout, cross-session 0902), action/event/gripper/arm/direction,
conditions normal/shuffled/no-vision/action-history, seeds 0–2.

**Object macro-F1 (test / mean over seeds):**

| condition | macro-F1 |
|---|---|
| shuffled | 0.1778 ± 0.0000 |
| vision | 0.5566 ± 0.0073 |
| majority | 0.1778 |

**Action / event (test):**

| condition | MAE h1 | MAE h8 | gripper F1 | arm acc |
|---|---|---|---|---|
| action_history | 0.0677 ± 0.0020 | 0.0787 ± 0.0043 | 0.404 | 1.000 |
| no_vision | 0.0526 ± 0.0063 | 0.0666 ± 0.0045 | 0.426 | 1.000 |
| shuffled_vision | 0.1224 ± 0.0042 | 0.1266 ± 0.0033 | 0.338 | 1.000 |
| vision | 0.1147 ± 0.0022 | 0.1206 ± 0.0020 | 0.299 | 1.000 |

**Verdict:** Object semantics in-session: normal 0.556 vs shuffled 0.178 (majority 0.178); cross-session 0.133 = majority (no transfer). Action: vision h8 0.121 vs no-vision 0.066 and action-history 0.079; shuffled 0.127; shuffled-eval does not degrade. Vision carries product identity in-session but no usable action/gripper advantage at this scale; arm accuracy is non-informative (all right).

The sample is deliberately small and pre-registered; it is not a task-success
or real-robot result.

## 5. Task D — PiPER X mainline

- Close-travel gate is already in main (57.0–59.5 mm tray band).
- New `--target-offset-cell-y` makes the 2026-12-02 +0.030 m operator offset
  explicit and test-covered; default 0.0.
- `docs/PIPER-MAINLINE-STATUS.md` records evidence, blockers and the real-robot
  checklist.
- Place is still open-loop and not seated; TCP/tool metrology, slip, stop
  latency and the DDS runtime remain open.
- **No motion was performed or authorized.**

## 6. Adoption

| item | repo | decision |
|---|---|---|
| experience pipeline (merged) | jcheng-learning | ADOPT |
| JCR-MMR-002 + PiPER cross-dataset validation | jcheng-learning | ADOPT |
| historical regression harness | jcheng-system | ADOPT |
| PiPER jaw offset + mainline status | jcheng-system | ADOPT |
| vision contribution protocol | jcheng-learning | INCUBATE |
| visual policy / ACT | jcheng-learning | INCUBATE |
| candidate motion primitives | jcheng-learning | INCUBATE |
| PiPER place closed loop | jcheng-system | DEFER |
| PiPER 10-20 Hz servo | jcheng-perception | DEFER |
| collision / AR5 calibration | jcheng-devices | DEFER |
| raw historical replay without resampling | jcheng-system | REJECT |
| vision superiority claim | jcheng-learning | DEFER |

## 7. Remaining blockers

- Vision: small pre-registered sample; no closed-loop task-success protocol.
- PiPER: place seating, TCP/jaw metrology, two-view disagreement, wrist depth,
  DDS runtime, expired lease cleanup.
- Cross-device: measured vs commanded semantics; no physical equivalence.

## 8. Artifacts

`CROSS_DATASET_VALIDATION.md`, `HISTORICAL_REGRESSION_REPORT.md`,
`VISUAL_CONTRIBUTION_REPORT.md`, `MAINLINE_READINESS.md`,
`EXPERIMENT_REGISTRY.json`, `ADOPTION_MATRIX.json`, `dashboard.html`,
`NEXT_ACTIONS.md`.
