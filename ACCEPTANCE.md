# Acceptance report — jcheng-learning

> Status: **pass (M1 pass L1) as of 2026-11-26; M2 inconclusive as of 2026-11-30;
> v0.3.0 release candidate reuses this evidence;
> M3 partial/L1 plus offline A17/D15/R8b, the `annot` extra (QA v2 / 1015 run),
> the JCR-MMR-002 offline conversion/journal/runtime surfaces and KIC G1–G1.2
> as of 2026-12-08; offline batch dataset QC as of 2026-12-10; LeRobot row
> mapping and pinned PiPER session mapping as of 2026-12-15; offline PiPER data
> replay recorded as of 2026-12-17.**
> Version: v0.3.0 (repository; the installed package version trails it by policy),
> pin `jcheng-interfaces` v0.5.0. Operator: JerichoCheng.
> Reviewer: pending.
> M1 scope: offline dataset schema, native store, validator, CLI, LeRobot v3
> reader/importer/exporter, synthetic generator and evidence.
> M2 scope: own-real dataset admission, the `piper_x` 1.1.0 profile
> calibration fix, formal 8000-micro-batch training, seed-0 reproducibility
> rerun, held-out teacher-forced evaluation and the `jcheng-benchmark` replay.
> M3 scope: ROS-free fail-closed inference core, `SkillIntent` contract
> mapping, the Jazzy intent node, the one-frame runtime-adapter smoke and the
> mock closed loop (L1/L2; the node publishes bounded intent on domain 42 and
> holds no lease; the system intake and the domain-42 relays are implemented in
> `jcheng-system` and `jcheng-perception`, without a cell deployment).
> The M2 pipeline, dataset and artifact-hash gates pass at L1. The formal
> policy-quality gate is `inconclusive` because `m2-action-error-v1` registers
> no thresholds and the benchmark exits 2. No policy-quality,
> closed-loop-control or hardware claim is made. No policy, device or motion
> command exists; the M3 node publishes intent only and the mock loop executes
> on a simulated plant. No robot was contacted.
> **Erratum (2026-12-19, audit F2-0004):** the M2 dataset
> `own-real-piper_x-20261129-000004` `truth_source=bus_read` provenance claim
> is corrected below. Its `measurements.jsonl` copies the state vector, so it
> is not independent measurement; the legacy dataset is rejected by current
> validation/formal admission, and old weights/metrics/raw evidence are
> retained. See [docs/ERRATA.md](docs/ERRATA.md).

## Progress through 2026-12-17

The only commit after the 2026-12-16 sync is the documentation sync for PiPER import and training evidence ([#80](https://github.com/JCHENG-Robotics/jcheng-learning/pull/80), 2026-12-17), which records the same-platform offline PiPER reimport from [#78](https://github.com/JCHENG-Robotics/jcheng-learning/pull/78): 179 historical episodes, 115,989 source rows preserved and 4,345 rows recovered, with the independent reader on the same host comparing 231,978 RGB pairs and 4,836 camera repeat flags. Formal training admission remains pending independent review, calibration binding and action acknowledgement; physical clock synchronization, calibration and execution remain unverified. No code, dataset export or policy result changed. The repository gate re-ran locally on 2026-12-17: **477 passed, 16 skipped** (optional `lerobot`/`av`/`sklearn` extras absent).

## Historical data replay (2026-12-15)

**Offline PiPER data replay.** [Learning #78](https://github.com/JCHENG-Robotics/jcheng-learning/pull/78) records a same-platform offline reimport of 179 historical episodes. It preserved 115,989 source rows and recovered 4,345 rows. Formal training admission remains pending independent review, calibration binding and action acknowledgement. The independent reader on the same host compared 231,978 RGB pairs and 4,836 camera repeat flags. The retained timestamps establish source-grid timing. Physical clock synchronization remains unverified.

## LeRobot import provenance and PiPER session mapping (2026-12-15)

- **Source-row and provenance preservation ([#78](https://github.com/JCHENG-Robotics/jcheng-learning/pull/78)).**
  The own-real PiPER and legacy dual-arm LeRobot imports keep selected source
  rows even when one or all camera images repeat, and annotate repeated images
  per camera. Each mapped row records its source and native index, exact video
  PTS, timing and source-bound transformation history. State-derived records
  stay **unverified for training**; copied bus evidence and self-comparisons
  are rejected as independent measurement evidence, malformed provenance is
  handled, existing files are preserved, and video decoders are bounded across
  file changes. See [docs/LEROBOT-ROW-MAPPING.md](docs/LEROBOT-ROW-MAPPING.md).
- **Pinned PiPER session mapping ([#79](https://github.com/JCHENG-Robotics/jcheng-learning/pull/79)).**
  Own-real PiPER imports now require a separately pinned session document
  (`jcheng.piper.session-mapping.v1`) passed with `--session-mapping` and
  `--mapping-sha256`; the generic range table and loose gripper override are no
  longer accepted. The document binds the source dataset and file digests,
  per-session evidence and basis (`runtime_snapshot` or
  `offline_reconstruction`), and separately derived leader/follower mappings
  (joint order, units, degree ranges, gripper stroke, sign and offsets). DQ-P02
  rechecks the pin, session links and calibration; a hash alone provides no
  independent review. See [docs/DATA.md](docs/DATA.md).
- **Scope.** These are offline tooling and validation changes. No dataset was
  re-exported for training, no policy result changed, and physical calibration,
  execution, independent measurements, physical timing and training approval
  remain unverified. Repository gate: **477 passed, 16 skipped** (local run
  2026-12-16; optional `lerobot`/`av`/`sklearn` extras absent).

## PiPER X historical kinematics audit (2026-12-08)

The [Learning audit](https://github.com/JCHENG-Robotics/jcheng-learning/pull/73) records 0 unmatched native states and 409 tests passed with 11 skipped at that merge. Its findings cover historical data and contract validation. Physical calibration remains unverified.

## KIC G1–G1.2 evidence (2026-12-08)

- G1 reconstructs the 1127-20 capture and establishes recorder semantics: the
  reference mapping reproduces 26,033/26,127 raw states at 5-decimal rounding
  (99.64%); 1127-20 is valid under it (9,600/9,600 frames, 0 firmware
  violations, 63 frames beyond the narrower URDF J4 limit) but remains
  **INFERRED**.
- G1.1 aligns 25,541/25,541 native states in order (0 unmatched, 0.0 maximum
  residual); the 586 skipped raw frames are image dedup (492 duplicate-state,
  94 unique-state). Ten datasets are inventoried; 1127-20 provenance was not
  recovered and cannot be upgraded from INFERRED.
- G1.2 reproduces image-level lineage: 26,127 raw → 25,541 kept, 51/51 episode
  counts and sequences match, one native top-camera PNG per episode matches
  decoded raw pixels.
- The canonical kinematic contract is a **repository-local candidate** with
  contract tests and a golden fixture; it is not a published interface and the
  J4 model-fitting offset is excluded.

## Offline batch dataset QC (2026-12-10)

`jcheng-dataset qc plan` deterministically samples episodes from a native
dataset, `qc decide` evaluates reviewer pass/fail records against a declared
failure percentage, and `convert --qc-selection` revalidates the decision and
exports only reviewed passing episodes. States are `approved` (exit 0),
`rejected` (1) and `pending_reviews` (4). Reviewer pseudonyms are
self-reported; no physical-capture validity is asserted.

## Historical observation replay (2026-12-07)

The [2026-12-06 batch report](evidence/20261206_dtc/batch_replay.json) records 51/51 observation-only episodes, 25,541 monotonic frames, and zero maximum state reconstruction error. It supplies no policy-quality or motion evidence.

## 1. Gates

| Gate | Command | Level | Result | Evidence |
|---|---|---|---|---|
| Repository gate | `bash scripts/check_repo_gate.sh` | L0 | pass | `evidence/20261126_m1/gate.txt` |
| Unit/integration tests | `bash scripts/check_repo_gate.sh` | L1 | pass (477 passed / 16 skipped in the locked test environment, 2026-12-17; `lerobot`/`av`/`sklearn`-dependent tests skip) | `tests/`; gate output |
| JCR-MMR-002 offline annotation/QA (`annot`) | `bash scripts/check_repo_gate.sh` (annot extra) | L1 | pass (QA v2 and 1015 run, 2026-12-05) | `src/jcheng_learning/annot/`; `tests/`; `docs/m4/01-OFFLINE-ANNOT.md` |
| KIC semantics/reconstruction tests | `pytest tests/test_piper_semantics.py` | L1 | pass (2026-12-08): reference mapping and 1127-20 validity; no physical calibration | `src/jcheng_learning/lerobot/piper_semantics.py`; `evidence/20261208_kic/` |
| KIC contract tests | `pytest tests/test_kinematic_contract.py tests/test_kinematic_portability.py` | L1 | pass (2026-12-08): canonical state schema, limit layers, sign/offset round-trip, golden fixture | `src/jcheng_learning/kinematics/contract.py`; `tests/fixtures/kic/piper_x_state.json` |
| Batch QC tests | `pytest tests/test_batch_qc.py tests/test_qc_export.py` | L1 | pass (2026-12-10): deterministic plan, decision states, export revalidation, selected-episode enforcement | `src/jcheng_learning/qc.py`; `tests/` |
| LeRobot row mapping / PiPER session mapping tests | `pytest tests/test_own_real_import.py tests/test_legacy_dualarm_import.py` | L1 | pass (2026-12-16): source row preservation, video PTS, transformation history, copied bus evidence rejection, pinned session mapping and lineage | `tests/`; `docs/LEROBOT-ROW-MAPPING.md`; `docs/DATA.md` |
| JCR-MMR-002 conversion/journal/runtime units | `pytest tests/test_jcr-mmr-002_*.py tests/test_recording_session.py tests/test_eval_units.py` | L1 | pass (2026-12-06); no real bridge, gateway or device | `src/jcheng_learning/lerobot/jcr-mmr-002_*`; `native/session.py`; `evaluate.py` |
| LeRobot 0.7.1 pin | `pyproject.toml` / `uv.lock` | L0 | pass (git source `712d75a8`, 2026-12-04) | `pyproject.toml`; `uv.lock` |
| Release policy | `cat release-policy.yaml` | L0 | pass (pyproject declared a package source) | `release-policy.yaml` |
| Isolated regression baseline | `uv sync --frozen --extra test` in a `/tmp` venv, then `python -m pytest` + gate | L0/L1 | pass (68 tests, gate OK, 2026-11-27) | `docs/REGRESSION-20261127.md`; `evidence/20261127_regression/summary.txt` |
| Contract pin (v0.5.0) | `pytest tests/test_contract.py` | L0 | pass | `capability.yaml`; `tests/test_contract.py` |
| M3 core/mapping tests | `pytest tests/test_m3_inference_core.py tests/test_m3_skill_intent.py` | L1 | pass (32 + 18 tests) | `tests/`; `docs/m3/00-PLAN.md`; `docs/m3/01-NODE.md` |
| M3 Jazzy node tests | `ros-jazzy` CI: build `jcheng-interfaces` v0.5.0 + `jcheng_learning_inference`, run node/observation tests | L1 | pass (4 tests) | `.github/workflows/ci.yml`; `ros2_ws/src/jcheng_learning_inference/test/test_node.py` |
| M3 adapter smoke | `python scripts/smoke_skill_adapter.py --checkpoint ... --dataset ...` | L1 | pass (one frame; `(50, 7)`, MAE 0.0628 rad, 927 MiB) | `evidence/20261130_m3-adapter-smoke/` |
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
| The JCR-MMR-002 offline annotation/QA modules parse config, map task→brand, detect gripper-close and assemble JSONL→parquet without absolute 5090 paths | L1 | `src/jcheng_learning/annot/`; tests; `docs/m4/01-OFFLINE-ANNOT.md` |
| Sealed JCR-MMR-002 events map to the 16-D ecosystem order, and projection/pre-flight derive a deterministic conversion identity | L1 | `lerobot/jcr-mmr-002_events.py`, `jcr-mmr-002_projection.py`, `jcr-mmr-002_conversion.py`; tests |
| The JCR-MMR-002 writer writes atomically with retry records, protects a mismatched target and optionally verifies and attaches media | L1 | `lerobot/jcr-mmr-002_writer.py`, `jcr-mmr-002_media.py`; tests; no media bytes unless `attach_media=True` |
| The JCR-MMR-002 journal fsyncs before ACK, repairs a partial tail and writes COMPLETE/INCOMPLETE manifests | L1 | `lerobot/jcr-mmr-002_journal.py`; 9 journal tests |
| The token media gateway normalizes references, verifies size/SHA-256, decodes rgb8/z16 and fails fast on 4xx | L1 | `lerobot/jcr-mmr-002_media_gateway.py`; tests; no live endpoint contacted |
| Pure policy I/O adapters emit ecosystem-order features and `ercs.crosslayer.action_chunk.v1` without torch/lerobot | L1 | `lerobot/jcr-mmr-002_policy.py`; tests |
| The checkpoint validator reads normalizer/config/safetensors headers and rejects a wrong 16-D or B3 order without loading the model | L1 | `inference/jcr-mmr-002_checkpoint.py`; tests |
| The recording session gate enforces opener identity, blocks an unacked sealed episode and fails closed on a full buffer | L1 | `native/session.py`; 14 tests |
| Evaluation metrics carry explicit units and per-frame per-dimension evidence | L1 | `evaluate.py`; `tests/test_eval_units.py`; legacy fields labelled |
| The verified reference recorder mapping reproduces the canonical native sequence and the 1127-20 reconstruction is valid under it | L1 | 26,033/26,127 at 5-decimal; 9,600/9,600 valid; `evidence/20261208_kic/`; no physical calibration |
| 25,541 native states are an exact ordered subsequence of the reference raw sequence; the 586 skipped frames are image dedup | L1 | 0 unmatched, 0.0 maximum residual; 492 duplicate-state / 94 unique-state drops; `evidence/20261208_kic/residual_analysis.json`; `evidence/20261208_kic_g12/image_dedup_audit.json` |
| The canonical kinematic contract round-trips signs/offsets/scales and keeps limit layers separate | L1 | `tests/test_kinematic_contract.py`; repository-local candidate only |
| QC plan/decide/export revalidate the dataset and enforce only reviewed passing episodes | L1 | `tests/test_batch_qc.py`; `tests/test_qc_export.py`; `qc.py` |

## 3. Not verified

| Item | Reason | Risk |
|---|---|---|
| Offline training and evaluation | Formal M2 training ran, but `m2-action-error-v1` has no thresholds and the benchmark is `inconclusive` | No policy-quality metric or pass exists |
| Inference intent behavior | The Jazzy node publishes bounded `SkillIntent` (L1), but there is no consumer in this repository and no cell deployment | Intent delivery to the real system is unverified |
| M3 end-to-end path | Camera keys are placeholders; the domain-42 state and camera relays are implemented outside this repository but not deployed on the cell | The mock/local path is not a cell integration |
| M3 adapter output quality | The smoke is one held-out frame, one seed, one checkpoint; flow-matching noise differs from the 388-frame evaluation | 0.0628 rad must not be read as an improvement |
| Full SO-101 image import | AV1 video was decoded (U1) but the 11,939-frame image import was not run | Image path on real public video is only partially exercised |
| SO-101 gripper semantics | Public data has no gripper range | Report is `inconclusive`, not pass |
| Video-mode export | Only image-mode export was run | `videos` mode remains unverified (U7) |
| Hardware behavior | No session; the node has no hardware path | Nothing to validate on the robot |
| JCR-MMR-002 annotation quality and detector accuracy | The pipeline is offline and covered by unit tests, but no dataset or weights ship in git and no accuracy metric was measured | Detection/QA accuracy on the 1015 corpus is unmeasured here |
| Ultralytics AGPL-3.0 compliance | YOLO-World is AGPL-3.0 and opt-in; legal sign-off is required before a runtime default or redistributed image | Licence obligation on any redistributed detector/weights |
| JCR-MMR-002 real bridge and Phase B motion | Phase A is a fake bridge; the Phase B dry run used a fake backend with `hardware_domain_mask=0`; no real endpoint, camera capture or motion | The live transport and a low-speed step remain unverified |
| Token media gateway against a live endpoint | Only unit tests with a fake transport; no gateway or secret was used | URL/redirect/auth behaviour on the real service is unverified |
| Checkpoint loading on this host | `jcr-mmr-002_loader` imports lerobot lazily; tests that need lerobot skip in the locked test environment | Loader behaviour with the real 0.7.1 stack is only recorded in external dry-run evidence |
| Annotation/detector accuracy | The 1015 QA run is recorded outside git on fixed detections; no accuracy metric is asserted here | Detection quality on new captures is unmeasured |
| HXE E02–E17 results | Research evidence under `runs/`; no frozen evaluation or policy training | Not a policy-quality result |
| KIC physical calibration and 1127-20 provenance | No recorder manifest, `MotorCalibration` file or session identity was recovered; the only recovered conversion project is a different dual-arm robot | `1127-20` stays INFERRED; limits and gripper direction are not physical truth |
| KIC historical 14-D bimanual semantics | Unit, sign, zero and gripper conventions are not verified; inter-arm extrinsic is unmeasured | Per-arm FK is a candidate, not a calibrated model |
| Canonical kinematic contract as an ecosystem interface | Repository-local candidate; no `jcheng-interfaces` review or version | Other repositories must not consume it as a published contract |
| QC reviewer decisions | Reviewer pseudonyms are self-reported; the QC path validates files, not capture validity | A QC `approved` is a selection decision, not dataset or physical validity |
| PiPER replay formal training admission and physical clock synchronization | The 2026-12-15 offline reimport is recorded, but formal training admission still needs independent review, calibration binding and action acknowledgement; physical clock sync is unverified | Replayed data is not admitted for training and source-grid timing is not physical clock truth |

## 4. Limitations

- M1 is offline. It never opens a camera, serial, CAN or GPIO device and never
  joins a DDS domain.
- The SO-101 quality report is intentionally `inconclusive`: an unknown gripper
  range cannot become a pass.
- The synthetic and public datasets live outside the repository; only summaries
  and reports are checked in.
- Image-mode LeRobot datasets embed image bytes in Parquet; the final dataset
  has no `images/` directory. Pixel equality is checked from the embedded image.
- The repository is MIT; datasets and model artifacts keep their own licenses.
- The M2.0 rehearsal is a harness check on synthetic/public data, not a policy
  quality result; the 6 GB GPU measurements only establish a memory envelope.
- The M3 wrapper, `SkillIntent` mapping and node are implemented at L1; the
  adapter smoke is one frame and the domain-42 intake/relay deployment is not
  claimed.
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

M2 harness tests were added after this M1 snapshot. The suite is 207 tests as of
2026-12-02: all 207 pass in the gate environment (`check_repo_gate.sh`); the bare
`pytest` needs the `test` extra and optional `lerobot`/`av` for the skipped
paths. It includes the own-real importer, the formal M2 config checks, the
`--reuse-exports` path, the M2 diagnostics harness, the M3 core/mapping tests,
the D15 event-stream consumer/JSON-line adapter, the R8b refill envelope and the
A17 legacy JCR-MMR-002 importer. They exercise the `jcheng-train`/`jcheng-eval` modules
without torch and are not an M1 claim. The M1 counts above remain the 2026-11-26
snapshot.

## 4.3 Post-M1 note — M2 formal training (2026-11-30)

The formal M2 path is now exercised end to end on own-real data:
`configs/m2/piper-x-own-real-v1.yaml` over `own-real-piper_x-20261129-000004`
(50 train episodes / 25,153 frames; held-out `ep_0050` / 388 frames), 8000
micro-batches (1000 optimizer updates at grad-accum 8), seed 0, on the 6 GB
RTX 3060. Peak reported memory was 3.80 GB. The final checkpoint is `008000`;
`model.safetensors` is `sha256:29de9ffe…b25ec4`. Held-out teacher-forced error
is `action_mae 0.1680 rad` / `action_rmse 0.2557 rad` over all 388 frames.
`m2-action-error-v1` registers no thresholds, so the benchmark verdict is
`inconclusive`; this is not an acceptance and no hardware claim applies. The
dataset's `truth_source=bus_read` provenance was later contradicted by the KIC
audit (`measurements.jsonl` copies state); this erratum leaves the historical
weights and metrics in place but reclassifies the dataset as legacy
copied-state, not independent measurement. See
`evidence/20261130_m2-formal-train/README.md` and [docs/ERRATA.md](docs/ERRATA.md).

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
> Scope: own-real PiPER X dataset, the `piper_x` 1.1.0 profile calibration,
> formal 8000-micro-batch run, seed-0 reproducibility rerun, held-out
> teacher-forced evaluation and the `jcheng-benchmark` replay.
> No closed-loop, policy-quality or hardware claim.
> **Erratum (2026-12-19, audit F2-0004):** the dataset's `bus_read` claim is
> contradicted by the KIC audit (`measurements.jsonl` copies state). The
> dataset is legacy copied-state, not independent measurement; old evidence
> and metrics remain preserved. See [docs/ERRATA.md](docs/ERRATA.md).

### 7.1 Gates

| Gate | Command | Level | Result | Evidence |
|---|---|---|---|---|
| Repository gate | `bash scripts/check_repo_gate.sh` | L0 | pass | `evidence/20261130_m2-acceptance/gate.txt` |
| Tests | `pytest -q tests` | L1 | pass (102 tests) | `evidence/20261130_m2-acceptance/pytest.txt` |
| Dataset admission | `jcheng-dataset validate` | L1 | pass (0 errors / 0 warnings; 51 eps / 25,541 frames) — structural quality only; `truth_source=bus_read` provenance corrected 2026-12-19 | `evidence/20261129_m2-formal-entry/own-real-piper_x-20261129-000004.quality.json`; [docs/ERRATA.md](docs/ERRATA.md) |
| Formal training | `jcheng-train formal --reuse-exports` | L1 | pass (8000 micro-batches / 1000 updates) | `evidence/20261130_m2-formal-train/train-record.json` |
| Reproducibility rerun | same config, seed and budget, new `--out` | L1 | pass (same record structure; weights bit-identical) | `evidence/20261130_m2-acceptance/reproducibility.json` |
| Held-out evaluation | `jcheng-eval --samples 388 --seed 0` | L1 | pass (388 frames, 7 dims, no NaN/Inf) | `evidence/20261130_m2-formal-train/eval.json` |
| Benchmark replay | `jcheng-benchmark run --spec docs/m2/suites/m2-action-error-v1.yaml` | L4 | **inconclusive** (exit 2; no thresholds) | `evidence/20261130_m2-formal-train/benchmark-report.json` |
| Profile calibration | `pytest tests/test_own_real_import.py`; profile/config review | L1 | pass — `piper_x` 1.1.0 firmware envelope and 2026-11-30 top/wrist calibration ids | `src/jcheng_learning/profiles/piper_x.yaml`; `configs/m2/piper-x-own-real-v1.yaml` |
| No hardware path | `pytest -q tests/test_no_hardware.py` | L0 | pass | `evidence/20261130_m2-acceptance/pytest.txt` |

### 7.2 Exit conditions (docs/m2/00-PLAN.md §5)

| # | Condition | Result |
|---|---|---|
| 1 | Accepted dataset (`pass`) with `dataset_id`, root hash and source class | pass (structural quality only; provenance corrected 2026-12-19) |
| 2 | Reproducible training: fixed seed/batch/steps/dependencies; same record structure | pass (weights bit-identical) |
| 3 | Hashed checkpoint and policy card; weights outside git | pass |
| 4 | Pre-registered evaluation and formal benchmark acceptance | **inconclusive** |
| 5 | own-real state `measured` with `truth_source=bus_read` | **corrected** — metadata label only; measurements copied state, not independent (F2-0004) |
| 6 | No hardware motion path | pass |

Overall: **inconclusive**. Condition 4 cannot be repaired after the fact: the
held-out episode was captured on 2026-11-29 and the metric was visible on
2026-11-30, so a threshold registered now would violate `EVAL.md` and the
benchmark protocol. M2 is not closed by a policy-quality pass. A v2 suite is
pre-registered for the next holdout (§7.8); it does not change this result.

### 7.3 Verified claims (M2)

| Claim | Level | Evidence |
|---|---|---|
| The own-real dataset passed structural quality checks (0 errors / 0 warnings); its `truth_source=bus_read` provenance is contradicted by the KIC audit (legacy copied-state, not independent measurement) | Corrected (2026-12-19) | `evidence/20261129_m2-formal-entry/own-real-piper_x-20261129-000004.quality.json`; `docs/KIC-HISTORICAL-DATA-AUDIT.md`; [docs/ERRATA.md](docs/ERRATA.md) |
| The `piper_x` 1.1.0 profile uses the firmware command envelope and the 2026-11-30 top/wrist calibration ids | L1 | `src/jcheng_learning/profiles/piper_x.yaml`; `tests/test_own_real_import.py` |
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
- The repository is MIT; datasets and model artifacts keep their own licenses.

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

## 8. M3 acceptance — inference intent (2026-11-30)

> Result: **partial / L1**. The ROS-free core, `SkillIntent` mapping, Jazzy
> node and one-frame runtime-adapter smoke are implemented and tested; the
> system intake, domain-42 relays and camera-key binding are external and not
> deployed on the cell. No consumer, lease, hardware or motion path exists in
> this repository.

### 8.1 Gates

| Gate | Command | Level | Result | Evidence |
|---|---|---|---|---|
| ROS-free core | `pytest tests/test_m3_inference_core.py` | L1 | pass (32 tests) | `tests/test_m3_inference_core.py`; `docs/m3/00-PLAN.md` |
| `SkillIntent` mapping | `pytest tests/test_m3_skill_intent.py` | L1 | pass (18 tests) | `tests/test_m3_skill_intent.py`; `docs/m3/01-NODE.md` |
| Jazzy node | CI `ros-jazzy`: build interfaces v0.5.0 + node; node/observation tests | L1 | pass (4 tests) | `.github/workflows/ci.yml`; `ros2_ws/src/jcheng_learning_inference/test/` |
| Adapter smoke | `scripts/smoke_skill_adapter.py` on the formal checkpoint | L1 | pass — `(50, 7)`, finite, MAE 0.0628 rad, 927 MiB, seed 0 | `evidence/20261130_m3-adapter-smoke/smoke.json` |
| No hardware path | static tests; node publishes intent only | L0 | pass | `tests/test_no_hardware.py`; `ros2_ws/src/jcheng_learning_inference/` |

### 8.2 Verified claims (M3)

| Claim | Level | Evidence |
|---|---|---|
| The core fails closed on stale/future clocks, unmeasured state, rate overrun, malformed/non-finite chunks, missing limits and per-step jumps | L1 | `tests/test_m3_inference_core.py`; 32 tests |
| A proposal maps to a bounded `SkillIntent` body with model/profile hashes, observation stamp and idempotency key | L1 | `tests/test_m3_skill_intent.py`; 18 tests |
| The node assembles state plus two camera frames and publishes `/jcheng/intent/skill` on domain 42 without a lease or device | L1 | `ros2_ws/src/jcheng_learning_inference/`; CI `ros-jazzy` |
| The runtime SmolVLA adapter loads the formal checkpoint and produces a finite 50x7 chunk on one held-out frame | L1 (one frame) | `evidence/20261130_m3-adapter-smoke/` |

### 8.3 Not verified (M3)

| Item | Reason | Risk |
|---|---|---|
| Intent delivery to the system | No consumer in this repository; the system intake is mock/local | The cell closed loop is unverified |
| Domain-42 relays | Implemented in `jcheng-system`/`jcheng-perception`; not deployed on the cell | The node's real inputs do not exist yet |
| Camera-key binding | `top`/`left_wrist` are placeholders, not the cell sources | A deployment decision, not a rename |
| Adapter output quality | One frame, one seed, one checkpoint | Not a distribution or success-rate claim |

## 9. Offline data/M3 additions (2026-12-02)

> Result: **pass at L1** for the new offline surfaces. They are data/transport
> plumbing only: no model load, no DDS, no lease, no device and no robot.

### 9.1 Gates

| Gate | Command | Level | Result | Evidence |
|---|---|---|---|---|
| A17 legacy JCR-MMR-002 import | `import-legacy-jcr-mmr-002` on the recorded slices and the full corpus | L1 | pass — 0813 ep0 943 frames, 0826 ep74 298 frames; 978 eps / 565,253 frames into 8 native datasets, all validate | `docs/LEGACY-JCR-MMR-002.md`; `tests/test_legacy_jcr-mmr-002.py` |
| D15 event stream | `pytest tests/test_event_stream.py` | L1 | pass (14 mock-transport tests: strict sequences, fsync-before-ACK, crash repair, ACK reconciliation) | `src/jcheng_learning/lerobot/event_stream.py`; `docs/event-stream.md` |
| D15 JCR-MMR-002 JSON-line adapter | `pytest tests/test_jcr-mmr-002_stream.py` | L1 | pass (11 fake-bridge tests incl. recorder round-trip) | `docs/jcr-mmr-002-stream-adapter.md` |
| R8b refill envelope | `pytest tests/test_refill.py` | L1 | pass (10 tests: generation per observation, stale/foreign ACK, over-acceptance) | `docs/refill.md` |
| Full suite and gate | `bash scripts/check_repo_gate.sh` | L1 | pass (477 passed / 16 skipped, 2026-12-17; 443 at 2026-12-10; 376 at 2026-12-06; 207 at the 2026-12-02 snapshot) | gate output |

### 9.2 Verified claims

| Claim | Level | Evidence |
|---|---|---|
| The `jcr-mmr-002` 16-dim profile imports both 2026-08/09 LeRobot v3 layouts by semantic name and records `commanded`/`command_cache` truth and source digests | L1 | `src/jcheng_learning/lerobot/legacy_jcr-mmr-002.py`; `tests/test_legacy_jcr-mmr-002.py` |
| Dataset member paths and hashing are bounded; a traversal or escaping member is rejected | L1 | `src/jcheng_learning/lerobot/`; `tests/test_legacy_jcr-mmr-002.py` |
| The canonical event-stream consumer is idempotent, fsyncs before ACK, repairs a partial tail and reconciles a remote ACK | L1 | `src/jcheng_learning/lerobot/event_stream.py`; `tests/test_event_stream.py` |
| The JCR-MMR-002 JSON-line adapter implements the `EventStreamClient` seam and never connects to a robot | L1 | `src/jcheng_learning/lerobot/jcr-mmr-002_stream.py`; `tests/test_jcr-mmr-002_stream.py` |
| A refill envelope binds one generation to one observation and rejects a stale or foreign ACK and over-acceptance | L1 | `src/jcheng_learning/refill.py`; `tests/test_refill.py` |
| The acceptance status vocabulary is normalized to `pass (M1 pass L1)`; the original M1 conclusion is unchanged | L0 | `ACCEPTANCE.md` header; `CHANGELOG.md` |

### 9.3 Not verified

| Item | Reason | Risk |
|---|---|---|
| JCR-MMR-002 Native IPC bridge | Only the JSON-line adapter exists; the vendor IPC bridge is not implemented | The legacy robot transport is not exercised |
| Full A17 policy use | The corpus is imported and validated; no training or evaluation on it is claimed | Data availability is not a policy result |
| Refill at runtime | Offline producer/ACK only; no DDS runtime, model or system consumer is wired | Continuous refill is not demonstrated on the cell |

## 10. JCR-MMR-002 offline conversion, journal and runtime surfaces (2026-12-05)

> Result: **pass at L1** for the offline/pure surfaces. Phase A/B runtime
> evidence is fake-bridge/fake-backend only; no real JCR-MMR-002 endpoint, camera
> capture, motion authorization or hardware qualification is claimed.

| Gate | Command | Level | Result | Evidence |
|---|---|---|---|---|
| Sealed-event projection | `pytest tests/test_jcr-mmr-002_events.py tests/test_jcr-mmr-002_projection.py` | L1 | pass — 16-D ecosystem order, command hold, media metadata only | `docs/JCR-MMR-002-EVENTS.md` |
| Conversion pre-flight | `pytest tests/test_jcr-mmr-002_conversion.py` | L1 | pass — contiguous frames, monotonic time, finite 16-D, deterministic `conversion_id` | same |
| Native writer/retry | `pytest tests/test_jcr-mmr-002_writer.py` | L1 | pass — atomic temp/rename, idempotent reuse, target protection, failed-record retry | same |
| Durable journal | `pytest tests/test_jcr-mmr-002_journal.py` | L1 | pass — 9 tests; contiguous/fsync/ACK/manifests/tail repair | `docs/JCR-MMR-002-EVENT-STREAM.md` |
| Media gateway | `pytest tests/test_jcr-mmr-002_media_gateway.py` | L1 | pass — normalize/verify/decode/retry; fake transport | `docs/JCR-MMR-002-MEDIA-GATEWAY.md` |
| Policy I/O and loader | `pytest tests/test_jcr-mmr-002_policy.py tests/test_jcr-mmr-002_loader.py` | L1 | pass — pure adapters; loader test skips without lerobot | `docs/JCR-MMR-002-POLICY-IO.md` |
| Checkpoint validation | `pytest tests/test_jcr-mmr-002_checkpoint.py` | L1 | pass — 16/16 normalizer, B3 order, no model load | `inference/jcr-mmr-002_checkpoint.py` |
| Live runtime Phase A | `pytest tests/test_jcr-mmr-002_runtime.py` | L1 | pass — fake bridge; lease/session/fault/ack semantics | `docs/JCR-MMR-002-LIVE-RUNTIME.md` |
| Recording session gate | `pytest tests/test_recording_session.py` | L1 | pass — 14 tests | `docs/RECORDING-SEMANTICS.md` |

Not verified: real bridge reconnect/fault behaviour, media gateway against the
live service, model loading/throughput on the target GPU, one real
operator-authorized step and any motion path.

## 11. Annotation QA v2 and evaluation metrics (2026-12-05)

> Result: **pass at L1** for QA v2 and unit-consistent metrics. The 1015 run
> used fixed detections and is recorded outside git; no detector accuracy or
> policy-quality claim follows.

| Gate | Command | Level | Result | Evidence |
|---|---|---|---|---|
| QA v2 | `pytest tests/test_annot_qa_verdict.py` | L1 | pass — timed other-brand ambiguity, wrist-first verdict, centre-crop fallback | `src/jcheng_learning/annot/qa.py`; `docs/m4/01-OFFLINE-ANNOT.md` |
| Full 1015 run | same detections, QA v1 vs v2 | L1 | v1 16 OK / 21 AMBIGUOUS / 4 UNVERIFIED → v2 centre-crop 41 OK / 0 flags | external run record |
| Unit-consistent metrics | `pytest tests/test_eval_units.py` | L1 | pass — joint rad / gripper m, per-frame per-dimension evidence, legacy fields labelled | `evaluate.py` |
| Frozen suite | `m2-action-error-v2` untouched | L0 | unchanged (`f9917ef0…`) | `docs/m2/suites/` |

Not verified: detector accuracy on new captures, QA verdicts on unseen brands,
and a benchmark pass (M2 remains `inconclusive`).
