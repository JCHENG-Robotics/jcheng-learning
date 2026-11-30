# Acceptance report — jcheng-learning

> Status: **M1 pass (L1) as of 2026-11-26; M2 inconclusive as of 2026-11-30.**
> Version: v0.2.0, pin `jcheng-interfaces` v0.5.0. Operator: JerichoCheng.
> Reviewer: pending.
> M1 scope: offline dataset schema, native store, validator, CLI, LeRobot v3
> reader/importer/exporter, synthetic generator and evidence.
> M2 scope: own-real dataset admission, formal 8000-micro-batch training,
> seed-0 reproducibility rerun, held-out teacher-forced evaluation and the
> `jcheng-benchmark` replay.
> M3 scope: ROS-free fail-closed inference core, `SkillIntent` contract
> mapping, the Jazzy intent node and the mock closed loop (L1/L2; the node
> publishes bounded intent on domain 42 and holds no lease; the system intake
> and the domain-42 relays are implemented in `jcheng-system` and
> `jcheng-perception`).
> The M2 pipeline, dataset and artifact-hash gates pass at L1. The formal
> policy-quality gate is `inconclusive` because `m2-action-error-v1` registers
> no thresholds and the benchmark exits 2. No policy-quality,
> closed-loop-control or hardware claim is made. No policy, device or motion
> command exists; the M3 node publishes intent only and the mock loop executes
> on a simulated plant. No robot was contacted.

## 1. Gates

| Gate | Command | Level | Result | Evidence |
|---|---|---|---|---|
| Repository gate | `bash scripts/check_repo_gate.sh` | L0 | pass | `evidence/20261126_m1/gate.txt` |
| Unit/integration tests | `uv run --frozen --extra test python -m pytest -q` | L1 | pass (68 tests, 2026-11-30; 65 at the M1 snapshot) | `evidence/20261126_m1/pytest.txt`; `docs/REGRESSION-20261127.md` |
| Isolated regression baseline | `uv sync --frozen --extra test` in a `/tmp` venv, then `python -m pytest` + gate | L0/L1 | pass (68 tests, gate OK, 2026-11-27) | `docs/REGRESSION-20261127.md`; `evidence/20261127_regression/summary.txt` |
| Contract pin (v0.5.0) | `pytest tests/test_contract.py` | L0 | pass | `capability.yaml`; `tests/test_contract.py` |
| No-hardware static tests | `pytest -q -v tests/test_no_hardware.py` | L0 | pass (4 tests) | `evidence/20261126_m1/no-hardware.txt` |
| M0 regression | original 13 tests | L0/L1 | pass | `evidence/20261126_m1/pytest.txt` |
| Synthetic quality | `jcheng-dataset validate` | L1 | pass | `evidence/20261126_m1/synthetic-quality.json` |
| Public import (pusht) | `jcheng-dataset import` + `validate` | L1 | pass (206 eps / 25,650 frames) | `evidence/20261126_m1/pusht-quality.json` |
| Public import (SO-101) | `jcheng-dataset import` + `validate` | L1 | inconclusive (gripper range unknown) | `evidence/20261126_m1/so101-quality.json` |
| LeRobot round-trip (synthetic) | official `LeRobotDataset` load | L1 | pass; state/action/image diff 0 | `evidence/20261126_m1/synthetic-roundtrip.json` |
| LeRobot round-trip (SO-101) | official `LeRobotDataset` load | L1 | pass; state/action diff 0 | `evidence/20261126_m1/so101-roundtrip.json` |
| Anomaly matrix | 17 injected cases | L1 | pass; each expected `DQ-*` fails | `evidence/20261126_m1/anomaly-matrix.json` |
| Mock integration | — | L2 | not applicable (no runtime) | — |
| Replay | — | L4 | not applicable (no policy) | — |
| Hardware | — | L5 | not applicable; no session authorized | — |

## 2. Verified claims

| Claim | Level | Evidence |
|---|---|---|
| The native schema validates and the writer/reader round-trips without data loss | L1 | `tests/test_native_roundtrip.py`; `evidence/20261126_m1/pytest.txt` |
| Synthetic output is deterministic for a fixed seed, `created_at` and lock | L1 | `tests/test_synthetic.py`; identical `root_sha256` |
| `lerobot/pusht` imports with exact state/action values | L1 | 206 eps / 25,650 frames; max diff 0; `pusht-quality.json`, `pusht-diff.json` |
| `lerobot/svla_so101_pickplace` imports and exports with exact tabular values | L1 | 50 eps / 11,939 frames; max diff 0; `so101-roundtrip.json` |
| The LeRobot v3 reader works without torch | L1 | core tests; pyarrow-only reader |
| The official writer produces a loadable v3 dataset (images and tabular) | L1 | U2 probe; synthetic and SO-101 round-trips |
| 17 anomalies are detected with the expected check ID and exit code 1 | L1 | `anomaly-matrix.json` |
| No device, vendor topic or motion service exists in the tree | L0 | `tests/test_no_hardware.py`; `no-hardware.txt` |
| The core path has no torch, ROS, GPU or network dependency | L0/L1 | `pyproject.toml`; core tests; `pytest.txt` |
| The M0 document set, manifest and CI still pass | L0/L1 | `gate.txt`; `pytest.txt` |
| The capability pin and contract hash match interfaces v0.5.0 | L0 | `tests/test_contract.py`; `capability.yaml` |
| The locked dependency set installs with `--frozen` on Python 3.12 and the 68 offline tests pass in an isolated venv | L1 | `docs/REGRESSION-20261127.md` |
| The M2.0 train/eval harness modules run without torch (rehearsal, not a policy) | L1 | `evidence/20261126_m2-rehearsal/`; 3 harness tests |

## 3. Not verified

| Item | Reason | Risk |
|---|---|---|
| Offline training and evaluation | Only the M2.0 rehearsal harness exists; formal M2 training and pre-registered evaluation are pending | No policy or policy-quality metric exists |
| Inference intent behavior | Not implemented (M3); only a Jazzy wrapper design plan | No runtime surface |
| M3 wrapper build/runtime | Planned on Jazzy; no code, topic or contract | Jazzy build and mock integration are unverified |
| Full SO-101 image import | AV1 video was decoded (U1) but the 11,939-frame image import was not run | Image path on real public video is only partially exercised |
| SO-101 gripper semantics | Public data has no gripper range | Report is `inconclusive`, not pass |
| Video-mode export | Only image-mode export was run | `videos` mode remains unverified (U7) |
| 6 GB GPU training | Not attempted | M2 must measure before committing to SmolVLA |
| Hardware behavior | No session; no inference node | Nothing to validate on the robot |

## 4. Limitations

- M1 is offline. It never opens a camera, serial, CAN or GPIO device and never
  joins a DDS domain.
- The SO-101 quality report is intentionally `inconclusive`: an unknown gripper
  range cannot become a pass.
- The synthetic and public datasets live outside the repository; only summaries
  and reports are checked in.
- Image-mode LeRobot datasets embed image bytes in Parquet; the final dataset
  has no `images/` directory. Pixel equality is checked from the embedded image.
- No `LICENSE` file exists; the organization license review is still open.
- The M2.0 rehearsal is a harness check on synthetic/public data, not a policy
  quality result; the 6 GB GPU measurements only establish a memory envelope.
- The M3 wrapper is a documented plan on Jazzy; it adds no runtime claim.
- No e-stop, brake, encoder or self-collision model exists on the platform. A
  software stop is not an e-stop.
- This report is an operator acceptance of M1, not an organization-wide or
  hardware acceptance.

## 4.1 Implementation deviations (recorded, intentional)

- Manifest/episode/provenance/profile/action-map use code-level validators; only
  the quality report has a standalone JSON Schema. Formal JSON Schemas for the
  data contract are an M2 interfaces item.
- `--sample-policy hold` is rejected in M1; only `strict` is implemented.
- `jcheng-dataset import` implements LeRobot v3 only; historical native data is
  read and validated directly, without a separate legacy adapter.
- `videos` export exists but is unverified (U7); M1 acceptance uses `images`.
- Two extra profiles (`pusht_2d`, `probe_2d`) exist only for the public
  benchmark and the test fixture; the production robot profiles remain four.

## 4.2 Post-M1 note

M2 harness tests were added after this M1 snapshot. The suite is 102 tests as of
2026-11-30, including the own-real importer, the formal M2 config checks, the
`--reuse-exports` path and the M2 diagnostics harness. They exercise the
`jcheng-train`/`jcheng-eval` modules without torch and are not an M1 claim. The
M1 counts above remain the 2026-11-26 snapshot.

## 4.3 Post-M1 note — M2 formal training (2026-11-30)

The formal M2 path is now exercised end to end on own-real data:
`configs/m2/piper-x-own-real-v1.yaml` over `own-real-piper_x-20261129-000004`
(50 train episodes / 25,153 frames; held-out `ep_0050` / 388 frames), 8000
micro-batches (1000 optimizer updates at grad-accum 8), seed 0, on the 6 GB
RTX 3060. Peak reported memory was 3.80 GB. The final checkpoint is `008000`;
`model.safetensors` is `sha256:29de9ffe…b25ec4`. Held-out teacher-forced error
is `action_mae 0.1680 rad` / `action_rmse 0.2557 rad` over all 388 frames.
`m2-action-error-v1` registers no thresholds, so the benchmark verdict is
`inconclusive`; this is not an acceptance and no hardware claim applies. See
`evidence/20261130_m2-formal-train/README.md`.

Still not verified: a formal `jcheng-benchmark` pass (thresholds unregistered),
closed-loop behavior and every hardware path (M3/M4). The M2 acceptance record
is §7.

## 4.4 Post-M1 note — M2 diagnostics (2026-11-30)

The formal `008000` checkpoint was analysed with two offline diagnostics that
are **not** part of EVAL.md v1 and are not acceptance:

- Shadow rollout on `ep_0050`: with the predicted action fed back as the next
  state, mean `action_mae` is 0.462 rad (last-10/first-10 steps 3.44x); the
  chunked open-loop run re-anchors every 50 steps and grows from 0.065 to
  0.253 rad inside a chunk. All 388 feedback steps stayed finite.
- Training-split overfitting control: 388 uniform training frames give
  `action_mae_valid` 0.1333 rad vs 0.1755 rad held out (ratio 0.760). The gap
  is not uniform across dimensions; this is mild overfitting, not memorisation.

The held-out teacher-forced rerun reproduced `0.1680 rad` exactly. These are
diagnostics under `docs/m2/DIAGNOSTICS.md`, not a success rate, acceptance or
hardware evidence; the benchmark verdict remains `inconclusive`. See
`evidence/20261130_m2-diagnostics/README.md`.

The 2026-11-27 isolated regression run reproduces the current 68 tests and the
gate on Python 3.12.3; it adds no M1 or policy claim. The 2026-11-29 v0.3.0 pin
is a manifest/test change only. The 2026-11-30 v0.5.0 repin adds the
`SkillIntent` contract; it is also a manifest/test change only, and the
capability stays `offline` until the node PR enables it.

## 4.5 Post-M1 note — M3 mock closed loop (2026-11-30)

The first end-to-end intent path ran locally at L2: a `piper_x` sim mock plant
(domain 43) → the system runtime on domain 42 with the simulation bridge → this
repository's Jazzy node with the formal `008000` checkpoint and 240 held-out
`ep_0050` frames (20 Hz feeder) → the system `SkillIntake` (domain 42). The
operator helper reset/armed the mock stack and took an exclusive arm lease.

Result: 16 intents produced 85 bounded `JOINT_STEP` records, all `COMPLETED`
with `bus_verified=true`, over 60 s; the node logged no `stale_observation`
refusal and exited 0 on SIGINT without a traceback. Three chunks were refused
by the learning core because an internal step exceeded `max_step_rad=0.3`.
Before the executor fix, the same topology (single-threaded `rclpy.spin`)
logged `stale_observation` at 850 ms and 563 ms and the node died with an
`RCLError` during shutdown; the fix uses a two-thread executor with separate
callback groups, a snapshot lock and a non-blocking tick lock.

Limitations: the camera frames are an open-loop replay and do not follow the
simulated arm; the inference latency in this run (4–7 s/chunk on a loaded host)
is above the system deadman, so each intent contributes about 5 steps before
the session aborts and the next intent restarts it. This is not policy quality,
closed-loop control or hardware evidence. See
`evidence/20261130_m3-closed-loop/README.md`.

## 5. Sign-off

| Role | Name | Date |
|---|---|---|
| Operator | JerichoCheng | 2026-11-30 |
| Reviewer | pending | — |

## 6. Machine-readable report

None for M1. The M1 quality reports validate against
`src/jcheng_learning/schemas/jcheng.dataset-quality-report.v1.schema.json` and
are stored under `evidence/20261126_m1/`. An M2 machine-readable report is
`evidence/20261130_m2-acceptance/acceptance-report.json` (§7.7); it validates
against `jcheng-interfaces/schemas/acceptance-report.v1.schema.json`.

## 7. M2 acceptance — offline training and evaluation (2026-11-30)

> Result: **inconclusive**. Dataset admission, formal training, reproducibility
> and artifact hashes pass at L1; the formal policy-quality gate is
> `inconclusive` because `m2-action-error-v1` declares no thresholds.
> Operator: JerichoCheng. Reviewer: pending.
> Scope: own-real PiPER X dataset, formal 8000-micro-batch run, seed-0
> reproducibility rerun, held-out teacher-forced evaluation and the
> `jcheng-benchmark` replay.
> No closed-loop, policy-quality or hardware claim.

### 7.1 Gates

| Gate | Command | Level | Result | Evidence |
|---|---|---|---|---|
| Repository gate | `bash scripts/check_repo_gate.sh` | L0 | pass | `evidence/20261130_m2-acceptance/gate.txt` |
| Tests | `pytest -q tests` | L1 | pass (102 tests) | `evidence/20261130_m2-acceptance/pytest.txt` |
| Dataset admission | `jcheng-dataset validate` | L1 | pass (0 errors / 0 warnings; 51 eps / 25,541 frames) | `evidence/20261129_m2-formal-entry/own-real-piper_x-20261129-000004.quality.json` |
| Formal training | `jcheng-train formal --reuse-exports` | L1 | pass (8000 micro-batches / 1000 updates) | `evidence/20261130_m2-formal-train/train-record.json` |
| Reproducibility rerun | same config, seed and budget, new `--out` | L1 | pass (same record structure; weights bit-identical) | `evidence/20261130_m2-acceptance/reproducibility.json` |
| Held-out evaluation | `jcheng-eval --samples 388 --seed 0` | L1 | pass (388 frames, 7 dims, no NaN/Inf) | `evidence/20261130_m2-formal-train/eval.json` |
| Benchmark replay | `jcheng-benchmark run --spec docs/m2/suites/m2-action-error-v1.yaml` | L4 | **inconclusive** (exit 2; no thresholds) | `evidence/20261130_m2-formal-train/benchmark-report.json` |
| No hardware path | `pytest -q tests/test_no_hardware.py` | L0 | pass | `evidence/20261130_m2-acceptance/pytest.txt` |

### 7.2 Exit conditions (docs/m2/00-PLAN.md §5)

| # | Condition | Result |
|---|---|---|
| 1 | Accepted dataset (`pass`) with `dataset_id`, root hash and source class | pass |
| 2 | Reproducible training: fixed seed/batch/steps/dependencies; same record structure | pass (weights bit-identical) |
| 3 | Hashed checkpoint and policy card; weights outside git | pass |
| 4 | Pre-registered evaluation and formal benchmark acceptance | **inconclusive** |
| 5 | own-real state `measured` with `truth_source=bus_read` | pass |
| 6 | No hardware motion path | pass |

Overall: **inconclusive**. Condition 4 cannot be repaired after the fact: the
held-out episode was captured on 2026-11-29 and the metric was visible on
2026-11-30, so a threshold registered now would violate `EVAL.md` and the
benchmark protocol. M2 is not closed by a policy-quality pass. A v2 suite is
pre-registered for the next holdout (§7.8); it does not change this result.

### 7.3 Verified claims (M2)

| Claim | Level | Evidence |
|---|---|---|
| The accepted own-real dataset is `pass` with 0 errors / 0 warnings and `truth_source=bus_read` | L1 | `evidence/20261129_m2-formal-entry/own-real-piper_x-20261129-000004.quality.json` |
| The formal runner refuses a mismatch and records the config hash, frozen split, exports and checkpoint hashes | L1 | `evidence/20261130_m2-formal-train/train-record.json`; `tests/test_m2_formal.py` |
| 8000 micro-batches / 1000 optimizer updates at seed 0 completed; checkpoint `008000` is hashed | L1 | `evidence/20261130_m2-formal-train/train-record.json` |
| A seed-0 rerun reproduced the same train-record structure and parameters, with bit-identical weights | L1 | `evidence/20261130_m2-acceptance/reproducibility.json` |
| The held-out evaluation produced 388 finite samples with 7 dimensions and chunk 50 | L1 | `evidence/20261130_m2-formal-train/eval.json` |
| `jcheng-benchmark` consumed the 388-row JSONL and reported `inconclusive` (exit 2) | L4 | `evidence/20261130_m2-formal-train/benchmark-report.json` |
| No device, DDS domain, lease or motion path exists | L0 | `tests/test_no_hardware.py` |

### 7.4 Not verified (M2)

| Item | Reason | Risk |
|---|---|---|
| Policy quality or suitability | No pre-registered threshold; benchmark inconclusive | The policy cannot be called good enough |
| Closed-loop control or task success | M2 is teacher-forced offline only | Behaviour under feedback is unknown |
| Cross-cell or cross-robot transfer | One cell and one temporal holdout episode | Overfit to this cell |
| Inference repeatability | The evaluation was not replayed; the checkpoint is bit-identical | No separate inference-repeat claim |
| Hardware behaviour | No L5 session | Nothing to validate on the robot |

### 7.5 Limitations

- M2 remains offline. It opens no camera, serial, CAN or GPIO device, publishes
  no topic and joins no DDS domain.
- A benchmark result is a project gate, not a safety certification.
- The mean error is not a uniform fit: p95 `action_mae` is 0.5563 rad against a
  0.1680 rad mean.
- The rerun record's `git_dirty: true` reflects another actor's uncommitted
  diagnostics work in the shared checkout; the training code was unchanged.
- No `LICENSE` file exists; the organization license review is still open.

### 7.6 Sign-off (M2)

| Role | Name | Date |
|---|---|---|
| Operator | JerichoCheng | 2026-11-30 |
| Reviewer | pending | — |

### 7.7 Machine-readable report

`evidence/20261130_m2-acceptance/acceptance-report.json` validates against
`jcheng-interfaces/schemas/acceptance-report.v1.schema.json`; the overall
result is `inconclusive`.

### 7.8 Next pre-registration (v2)

`docs/m2/EVAL-v2.md` and `docs/m2/suites/m2-action-error-v2.yaml` register a
first-step (`chunk step 0`) action-MAE gate of ≤1°
(`0.017453292519943295 rad`) for the **next** holdout. The derivation uses the
declared 0.12 × 0.10 m shelf slot, a 10 mm per-side margin and a 0.6 m
effective lever arm; it does not use the 2026-11-30 result. The suite must not
be run against the 2026-11-30 samples, and `ep_0050` must not be reused. A
benchmark pass on the new holdout is still required to close M2.
