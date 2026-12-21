# jcheng-learning

**English** | [简体中文](README.zh-CN.md)

> Status: **Experimental** as of 2026-12-17. Version 0.3.0 release candidate,
> pin `jcheng-interfaces` v0.5.0. The installed package version deliberately
> trails the repository `VERSION` and is declared in `release-policy.yaml` (a
> package source, not a repository version source).
> M1 offline dataset infrastructure is complete; the formal M2 run produced a
> hashed SmolVLA checkpoint, a seed-0 reproducibility rerun with bit-identical
> weights and a held-out teacher-forced evaluation. The formal benchmark gate
> is `inconclusive` (no thresholds), so no policy-quality claim is made. An
> erratum on 2026-12-19 corrects the M2 dataset provenance: the legacy
> `own-real-piper_x-20261129-000004` `truth_source=bus_read` claim is not
> independent measurement because `measurements.jsonl` copied the state; old
> weights and metrics are retained. See [docs/ERRATA.md](docs/ERRATA.md). The
> legacy JCR-MMR-002 dual-arm corpus (A17) now imports through a semantic-name
> importer (`jcr-mmr-002`, 16 dims) and the JCR-MMR-002 JSON-line event-stream
> adapter (D15) sits behind the canonical event-stream consumer; the
> observation-bound refill envelope (R8b) binds a proposal to an observation
> generation. All three are offline and no robot is contacted. The
> `piper_x` profile is 1.1.0 with the firmware command envelope and the
> 2026-11-30 top/wrist calibration ids. The M3 ROS-free core, `SkillIntent`
> mapping, Jazzy intent node and a one-frame runtime-adapter smoke are in
> place: the node publishes bounded intent on domain 42 and holds no lease.
> The system intake and the domain-42 observation relays exist outside this
> repository (system mock/local, perception relay) but are not deployed on the
> cell, and the node's camera keys are still placeholders. It has no policy in
> the tree, no device access and no motion authority.
> Since 2026-12-05 the JCR-MMR-002 sealed-episode path is absorbed as pure, testable
> modules: sealed events → 16-D ecosystem order (`L7, LG, R7, RG`), episode
> projection, conversion pre-flight, native writer with retry records and
> optional verified media attachment, a durable event journal (fsync before
> ACK, crash-tail repair, COMPLETE/INCOMPLETE manifests), a token media-gateway
> fetcher, pure policy I/O adapters, and a read-only checkpoint validator. A
> Phase A live-runtime skeleton (`JCR-MMR-002VlaController`) is exercised only against
> a **fake** bridge; a Phase B dry run used the real C++ bridge with a fake
> backend and no hardware. A recording session gate adds `(episode_id,
> consumer_token)` identity, unacked-episode blocking and a fail-closed buffer.
> The `lerobot` extras pin upstream 0.7.1 (git commit `712d75a8`). Evaluation
> metrics are now unit-explicit (joint rad, gripper m) with per-frame
> per-dimension evidence. The optional `annot` extra adds JCR-MMR-002 offline bottle
> annotation and dataset QA (QA v2 with timed ambiguity and a wrist
> centre-crop fallback); the full 1015-corpus run is recorded outside git, and
> HXE E02–E17 experimental evidence is recorded under
> `runs/historical-experience-utilization/`.
> Since 2026-12-08 the KIC historical-data work reconstructs the 1127-20
> capture under the reference-verified recorder mapping, audits ten accessible
> PiPER X datasets and publishes a repository-local canonical kinematic contract
> candidate plus image-level dedup lineage. Since 2026-12-10 offline batch
> dataset QC (`jcheng-dataset qc plan|decide`, `--qc-selection`) gates a
> reviewed episode subset for LeRobot export. Since 2026-12-15 LeRobot imports
> preserve source rows, exact video PTS and measurement provenance, and own-real
> PiPER imports require a pinned session mapping with lineage verification.
> No policy-quality, hardware or motion claim follows from these offline paths.
> English canonical; the Chinese README is a translation.

`jcheng-learning` is the L3 learning capability of the JCHENG ecosystem. Its
charter is to turn recorded robot episodes into versioned datasets, train and
evaluate policies offline, and — only from M3 — publish skill **intent** for the
system layer to validate and execute. It never drives a device, never rebuilds
motion itself and never bypasses `jcheng-system`.

## Progress through 2026-12-17

The only commit after the 2026-12-16 sync is the documentation sync for PiPER
import and training evidence
([#80](https://github.com/JCHENG-Robotics/jcheng-learning/pull/80), 2026-12-17).
It records the same-platform offline PiPER reimport from
[#78](https://github.com/JCHENG-Robotics/jcheng-learning/pull/78): 179 historical
episodes, 115,989 source rows preserved and 4,345 rows recovered, with the
independent reader on the same host comparing 231,978 RGB pairs and 4,836
camera repeat flags. Formal training admission remains pending independent
review, calibration binding and action acknowledgement. No code, dataset export
or policy result changed, and physical clock synchronization, calibration and
execution remain unverified. The repository gate re-ran locally on 2026-12-17:
**477 passed, 16 skipped** (optional `lerobot`/`av`/`sklearn` extras absent).

## Historical data replay (2026-12-15)

**Offline PiPER data replay.** [Learning #78](https://github.com/JCHENG-Robotics/jcheng-learning/pull/78) records a same-platform offline reimport of 179 historical episodes. It preserved 115,989 source rows and recovered 4,345 rows. Formal training admission remains pending independent review, calibration binding and action acknowledgement.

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

## PiPER X historical kinematics (KIC G1–G1.2, 2026-12-08)

The [Learning audit](https://github.com/JCHENG-Robotics/jcheng-learning/pull/73)
reconstructs the `1127-20` capture and audits the historical corpus:
25,541 / 25,541 native states match the reference raw sequence in order with 0
unmatched and 0.0 maximum residual; the 586 skipped raw frames are the
documented image dedup (492 duplicate-state, 94 unique-state), not mapping
errors. The verified reference mapping `RANGE_M100_100` → calibration degrees →
radians reproduces 26,033 / 26,127 states at 5-decimal rounding (99.64%).
`1127-20` is valid under that arm mapping (9,600 / 9,600 frames, 0 firmware
violations, 63 frames beyond the narrower URDF J4 limit) but remains
**INFERRED**, not verified, because no recorder manifest or calibration exists.
Ten accessible PiPER X datasets are inventoried with explicit semantic status.
The canonical kinematic schema in `docs/KIC-CANONICAL-KINEMATIC-CONTRACT.md` is a
**repository-local candidate**, not a published cross-repository interface;
limit layers stay separate and the J4 model-fitting offset is not part of it.
Image-level lineage reproduces 26,127 raw → 25,541 kept frames and 51/51 episode
counts. Physical calibration, gripper-direction ground truth and independent 6-D
observation remain unverified; no hardware or motion evidence is claimed.

## Historical observation replay (2026-12-07)

The [offline batch replay](evidence/20261206_dtc/batch_replay.json) covered 51/51 authorised historical episodes (25,541 frames). The [data collection inventory](docs/data-collection-inventory.v1.json) tracks dataset provenance and availability.

## Offline batch dataset QC (2026-12-10)

`jcheng-dataset qc plan` samples a native dataset deterministically, `qc decide`
evaluates reviewer pass/fail records against a pre-declared failure percentage,
and `convert --qc-selection` revalidates the decision before exporting only
reviewed passing episodes. The decision is `approved`, `rejected` or
`pending_reviews` with exit `0`/`1`/`4`. Reviewer pseudonyms are self-reported;
the QC path is local and offline and does not validate physical capture. See
[docs/DATASET-QC.md](docs/DATASET-QC.md).

## Scope and boundary

| Item | This repository |
|---|---|
| Layer | L3 capability (`capability.yaml`) |
| Inputs | Recorded episodes exported by an operator, public LeRobot v3 datasets, deterministic synthetic data |
| Outputs | Immutable native datasets (`jcheng.dataset.v1`), quality reports, LeRobot v3 exports, and model artifacts from M2 |
| Motion authority | None in v0.2.0 (`safety.class: offline`, empty runtime surface); M3 adds skill intent on domain 42 only through a contract-first PR |
| Hardware access | `none` |
| Owned devices | none |
| Forbidden | device access, vendor topics, `/cmd_vel`, `/move_action`, `ExecuteMotion`, fabricated sensor data, datasets or model weights in git |

The system layer is the only origin of motion. The perception layer is the only
source of advisory targets. A policy produced here may propose an action; the
system layer applies the control lease, deadman, limits and the stop latch
before anything moves.

## M1 capabilities (v0.2.0)

- **Dataset contract** — `jcheng.dataset.v1` / `jcheng.episode.v1` /
  `jcheng.provenance.v1`; immutable `dataset_id`, `SHA256SUMS`, per-stream
  timestamps, commanded/measured separation and `source_class`
  (`synthetic / simulation / public-real / own-real`).
- **Robot profiles** — ArmPi Ultra, Gate-2, Piper X and SO-101 (import only),
  plus PushT 2D, a probe fixture, and `jcr-mmr-002` (alias `jcr-mmr-002`, 16-dim JCR-MMR-002 legacy
  import). Profiles are data, not code branches.
- **Validator** — the `DQ-*` gate covers layout, hashes, time, joint order,
  dimensions, units, gripper conventions, limits, NaN/Inf, images and
  provenance. It never repairs a dataset.
- **Action-space mapping** — explicit per-dimension affine rules
  (`action_map.py`), including the ArmPi raw `r_joint` → canonical gripper map;
  no implicit reordering or unit change.
- **Adapters** — a read-only LeRobot v3 reader (pyarrow, no torch), a public
  importer to the native store, and an exporter that calls the official
  `LeRobotDataset.create/add_frame/save_episode/finalize`.
- **CLI** — `jcheng-dataset synth|inspect|validate|stats|report|import|import-legacy-jcr-mmr-002|convert|hash`
  with stable exit codes `0/1/2/3/4`.
- **Deterministic synthetic data** — same seed, fixed `created_at` and locked
  dependencies produce the same `root_sha256`.

The design and the frozen data contract are in [docs/m1/](docs/m1/00-INDEX.md).
M1 evidence is in [evidence/20261126_m1/](evidence/20261126_m1/README.md).

## M2 status (2026-11-30; provenance corrected 2026-12-19)

> **Erratum (2026-12-19, audit F2-0004).** The `truth_source=bus_read` claim
> in this section was overstated. `docs/KIC-HISTORICAL-DATA-AUDIT.md` records
> that `measurements.jsonl` is a copy of `observation.state`, so its zero
> reconstruction error is self-comparison, not independent measurement. The
> legacy dataset does not qualify as independently measured; current validation
> reports `DQ-P07` inconclusive and formal M2 admission rejects it. The old
> weights, metrics, logs and raw evidence are preserved and remain attributed
> to this legacy dataset. See [docs/ERRATA.md](docs/ERRATA.md).

- **Dataset.** `own-real-piper_x-20261129-000004` (51 episodes / 25,541
  frames) passed structural quality checks (0 errors / 0 warnings), but its
  declared `truth_source=bus_read` was not independent evidence: the audit
  found `measurements.jsonl` copied the state vector. It is a legacy
  copied-state dataset, not an independently measured one.
- **Training.** The historical formal run (on that legacy dataset) used 50
  train episodes / 25,153 frames and a frozen `ep_0050` holdout / 388 frames:
  8000 micro-batches, 1000 optimizer updates at grad-accum 8, seed 0, on the
  6 GB RTX 3060. Checkpoint `008000` is hashed and stored outside git.
- **Reproducibility.** A seed-0 rerun reproduced the same train-record
  structure and parameters; all weights and processor files are bit-identical
  (only `train_config.json` differs by output path/time).
- **Evaluation.** Teacher-forced over the 388 held-out frames (legacy
  dataset): `action_mae` 0.1680 rad and `action_rmse` 0.2557 rad (p95 MAE
  0.5563 rad).
- **Benchmark.** `jcheng-benchmark` ran `m2-action-error-v1` and returned
  `inconclusive` (exit 2) because the frozen suite has no thresholds. Policy
  quality is unverified; M2 is not closed by a quality pass.
- **Next gate (pre-registered).** `m2-action-error-v2` gates the first-step
  (`chunk step 0`) action MAE at ≤1° (`0.017453 rad`), derived from the
  declared shelf-slot geometry. It does not apply to the 2026-11-30 samples; a
  new holdout capture and benchmark run are required.

See [evidence/20261130_m2-acceptance/](evidence/20261130_m2-acceptance/README.md).

## M3 and regression status

- **M3 ROS-free inference core (L1, 2026-11-30).** `jcheng_learning.inference`
  is a fail-closed proposal path with a pinned-artifact check, observation
  freshness and measured-truth requirements, rate limiting, profile
  joint/gripper bounds and a per-step guard. It starts no node, publishes
  nothing, holds no lease and loads no model; 32 tests.
- **M3 Jazzy intent node and mock closed loop (L1/L2, 2026-11-30).** The thin
  Jazzy node publishes `/jcheng/intent/skill` on domain 42 (7 ROS tests,
  including the executor concurrency cases); the runtime adapter smoke loads
  the formal checkpoint; the first mock closed loop (sim plant → system
  `SkillIntake`) turned 16 intents into 85 bounded `JOINT_STEP`s, all
  `COMPLETED`, with no stale observation refusal and a clean node shutdown.
  Integration only — not policy quality, closed-loop control or hardware. See
  [docs/m3/01-NODE.md](docs/m3/01-NODE.md) and
  [evidence/20261130_m3-closed-loop/](evidence/20261130_m3-closed-loop/README.md).
- **Regression baseline (2026-11-27).** An isolated Python 3.12 venv
  (`uv sync --frozen --extra test`) passes 68 tests and the repository gate;
  the host interpreter has no project dependencies. L1 only, not ROS,
  simulation or hardware validation. See
  [docs/REGRESSION-20261127.md](docs/REGRESSION-20261127.md).
- **M2.0 rehearsal (L1, superseded by the formal run above).** The
  `jcheng-train`/`jcheng-eval` harness and policy card, the measured batch-8
  envelope, the multi-seed sweep and the gradient-accumulation rehearsal are
  recorded; no policy-quality claim.

## Repository layout

```text
jcheng-learning/
├── pyproject.toml                 # package, console script, extras, pytest config
├── uv.lock                        # locked core/test/video/lerobot resolution
├── capability.yaml                # admission manifest (offline, hardware_access: none)
├── src/jcheng_learning/
│   ├── cli.py                     # jcheng-dataset
│   ├── native/                    # native reader/writer, recording session gate
│   ├── lerobot/                   # v3 reader/importer/exporter, JCR-MMR-002 conversion,
│   │                              #   journal, media gateway, policy I/O, runtime
│   ├── inference/                 # fail-closed core, JCR-MMR-002 checkpoint/loader, metrics
│   ├── validate/                  # DQ-* engine and report
│   ├── annot/                     # optional JCR-MMR-002 offline annotation + QA (annot extra)
│   ├── profiles/                  # robot-adapter.yaml files + registry
│   └── schemas/                   # JSON Schema files
├── tests/                         # unit, CLI, native, LeRobot reader/import tests
├── docs/
│   ├── ARCHITECTURE.md            # data, training and inference planes
│   ├── DATA.md                    # dataset layout, provenance and integrity rules
│   ├── INTEGRATION.md             # admission, lease and failure semantics
│   ├── m1/                        # M1 design package (Chinese)
│   └── m2/                        # M2 plan and frozen evaluation protocol
├── evidence/20261126_scaffold/    # M0 evidence record
├── evidence/20261126_m1/          # M1 offline evidence record
├── evidence/20261130_m2-formal-train/ # formal M2 training evidence
├── evidence/20261130_m2-acceptance/   # M2 acceptance record
├── VERSION / CHANGELOG.md / ACCEPTANCE.md / ROADMAP.md
└── LICENSE-REVIEW.md
```

## Requirements

- Python 3.12 and `uv` 0.13.x for the locked environment.
- Core: `PyYAML`, `pyarrow`, `numpy`, `Pillow`, `jsonschema`,
  `huggingface_hub`. No ROS, no torch and no GPU for the core path.
- Optional `video` extra: `av==15.1.0` for AV1/MP4 decode.
- Optional `lerobot` extra: `lerobot[dataset] @ git+https://github.com/huggingface/lerobot@712d75a8ae62b1ddb9219992ad10c118241eb13a`
  (upstream 0.7.1, the B3 fork base; PyPI has no 0.7.1 release) for the
  official writer and compatibility oracle. It pulls torch; the core CI does
  not install it.
- Operator-side storage for datasets and model artifacts, outside this
  repository. Weight files belong in `/opt/jcheng/models/`; recordings and
  datasets never enter git.

## Quick start

```bash
# Core environment (no torch)
uv sync --frozen --extra test

# Generate and validate a deterministic synthetic dataset
uv run jcheng-dataset synth --profile armpi_ultra --out /tmp/jcheng-m1 \
  --episodes 2 --frames 8 --fps 10 --seed 0 --image-size 64x48
uv run jcheng-dataset validate /tmp/jcheng-m1/synthetic-armpi_ultra-00000000

# Tests and gate
uv run --frozen --extra test python -m pytest -q
bash scripts/check_repo_gate.sh
```

LeRobot export requires the optional extra:

```bash
uv sync --frozen --extra lerobot --extra video
uv run --extra lerobot jcheng-dataset convert /tmp/jcheng-m1/synthetic-armpi_ultra-00000000 \
  --to lerobot --out /tmp/jcheng-m1-export --mode images
```

Episode subsets are exported by id (unknown, duplicate or empty selections are
rejected): `jcheng-dataset convert ... --episodes ep_0000,ep_0001`.

For reviewed subsets, use `jcheng-dataset qc plan` to sample a native dataset,
record a local review for each sampled episode, then run `jcheng-dataset qc decide`.
Pass the approved decision to `jcheng-dataset convert ... --qc-selection decision.json`
to export the reviewed passing episodes. [Offline dataset quality control](docs/DATASET-QC.md)

Formal M2 uses a pre-registered config and refuses a mismatched dataset. Keep
the training venv outside the repository so the repository gate does not scan
installed packages:

```bash
export UV_PROJECT_ENVIRONMENT="$HOME/.cache/jcheng-learning/venv"
uv sync --frozen --extra test --extra lerobot --extra video --extra training

# Validate config, dataset id, root hash and frozen split; no GPU, no export
uv run jcheng-train formal \
  --config configs/m2/piper-x-own-real-v1.yaml \
  --dataset-root <native-dataset-root> --dry-run

# Export both splits and train (operator-run with an explicit budget)
uv run jcheng-train formal \
  --config configs/m2/piper-x-own-real-v1.yaml \
  --dataset-root <native-dataset-root> \
  --work-dir <lerobot-export-dir> --out <artifact-dir>
```

The formal entry rejects a wrong `dataset_id`, root hash, profile or source
class, a split that overlaps or names unknown episodes, own-real state that is
not `measured` with `truth_source=bus_read`, imported/copied-state provenance,
and any episode lacking independent measurement evidence. With
`truth_source=bus_read`, each episode must carry valid `measurements.jsonl`
records with a non-state source, `independent` not false, and finite
`positions_rad` covering the episode span; a genuine independent control sample
is admitted on that evidence, while state-derived records and the legacy
copied-state import are rejected. The run record stores the config hash, the
frozen split, both exports and the checkpoint hashes. A rehearsal run is still
available: `jcheng-train rehearsal --train <lerobot-root> --out <dir>`.

The operator-run compatibility suite is in [compat/](compat/README.md).

## Validation status

| Claim | Status | Evidence |
|---|---|---|
| Repository gate and unit tests pass | Verified (L0/L1, 2026-12-17) | `bash scripts/check_repo_gate.sh`: 477 passed / 16 skipped in the locked test environment; gate OK |
| JCR-MMR-002 sealed-episode conversion (events → 16-D ecosystem order, projection, pre-flight, writer/retry, media verification) | Verified (L1, 2026-12-05) | `src/jcheng_learning/lerobot/jcr-mmr-002_{events,projection,conversion,writer,media}.py`; `tests/test_jcr-mmr-002_*`; `docs/JCR-MMR-002-EVENTS.md` |
| Durable JCR-MMR-002 event journal (fsync-before-ACK, crash-tail repair, manifests) | Verified (L1, 2026-12-05) | `src/jcheng_learning/lerobot/jcr-mmr-002_journal.py`; `tests/test_jcr-mmr-002_journal.py`; `docs/JCR-MMR-002-EVENT-STREAM.md` |
| Token media-gateway fetcher | Verified (L1, 2026-12-04) | `src/jcheng_learning/lerobot/jcr-mmr-002_media_gateway.py`; `tests/test_jcr-mmr-002_media_gateway.py`; no live gateway was contacted |
| Pure policy I/O adapters and checkpoint metadata validation | Verified (L1, 2026-12-05) | `lerobot/jcr-mmr-002_policy.py`; `inference/jcr-mmr-002_checkpoint.py`; `tests/test_jcr-mmr-002_policy.py`, `test_jcr-mmr-002_checkpoint.py` |
| Phase A JCR-MMR-002 live-runtime skeleton | Verified (L1, fake bridge only, 2026-12-05) | `lerobot/jcr-mmr-002_runtime.py`; `tests/test_jcr-mmr-002_runtime.py`; `docs/JCR-MMR-002-LIVE-RUNTIME.md`; no real bridge or motion |
| Recording session gate (identity, unacked blocking, fail-closed buffer) | Verified (L1, 2026-12-04) | `src/jcheng_learning/native/session.py`; 14 tests; `docs/RECORDING-SEMANTICS.md` |
| Unit-consistent evaluation metrics with frame-level evidence | Verified (L1, 2026-12-05) | `src/jcheng_learning/evaluate.py`; `tests/test_eval_units.py`; joint rad and gripper m |
| LeRobot 0.7.1 pin | Verified (L0, 2026-12-04) | `pyproject.toml` git source `712d75a8`; `uv.lock`; loader smoke |
| Isolated regression baseline | Verified (L1, 2026-11-27) | [docs/REGRESSION-20261127.md](docs/REGRESSION-20261127.md); 68 tests, gate OK |
| Contract pin `jcheng-interfaces` `>=0.5,<0.6` | Verified (L0, 2026-11-30) | `capability.yaml`; `tests/test_contract.py` |
| M2 `piper_x` profile 1.1.0 (firmware envelope + 2026-11-30 calibration ids) | Verified (L1, 2026-11-30) | `src/jcheng_learning/profiles/piper_x.yaml`; `configs/m2/piper-x-own-real-v1.yaml`; `tests/test_own_real_import.py` |
| M3 ROS-free inference core | Verified (L1, 2026-11-30) | 32 tests; no topic, DDS, lease or model load; [docs/m3/00-PLAN.md](docs/m3/00-PLAN.md) |
| M3 SkillIntent mapping (contract body) | Verified (L1, 2026-11-30) | 18 tests; maps the core proposal to the merged `SkillIntent` body; [docs/m3/01-NODE.md](docs/m3/01-NODE.md) |
| M3 Jazzy intent node | Verified (L1, 2026-11-30) | `ros-jazzy` CI: 7 node tests incl. executor concurrency; publishes `/jcheng/intent/skill`, no lease or hardware; consumer covered by the L2 row; [docs/m3/01-NODE.md](docs/m3/01-NODE.md) |
| M3 runtime adapter smoke (formal checkpoint) | Verified (L1, 2026-11-30) | frame 0: `(50, 7)`, MAE 0.0628 rad; one frame, not an evaluation; [evidence/20261130_m3-adapter-smoke/](evidence/20261130_m3-adapter-smoke/README.md) |
| M3 mock closed loop (intent → system intake) | Verified (L2, 2026-11-30) | sim plant + formal checkpoint + `ep_0050` frames: 16 intents → 85 `JOINT_STEP`s, all `COMPLETED`, 0 stale refusals, clean node shutdown; mock only, not policy quality or hardware; [evidence/20261130_m3-closed-loop/](evidence/20261130_m3-closed-loop/README.md) |
| M0 scaffold and admission manifest | Verified (L0/L1, 2026-11-26) | `evidence/20261126_scaffold/`; CI run 45733617970 |
| Native dataset schema, validator and CLI | Verified (L1, 2026-11-26) | `evidence/20261126_m1/`; 65 tests at M1 acceptance (477 passed / 16 skipped on 2026-12-17) |
| KIC PiPER recorder semantics and 1127-20 reconstruction | Verified (L1, 2026-12-08): reference mapping reproduces 26,033/26,127 raw states; 1127-20 reconstruction is INFERRED | `src/jcheng_learning/lerobot/piper_semantics.py`; `tests/test_piper_semantics.py`; `evidence/20261208_kic/` |
| KIC historical residual and full dataset audit | Verified (L1, 2026-12-08): 25,541/25,541 ordered, 0 unmatched; 10 datasets inventoried; 1127-20 provenance NOT recovered | `evidence/20261208_kic/residual_analysis.json`; `historical_dataset_inventory.json`; `docs/KIC-FULL-DATASET-AUDIT.md` |
| KIC canonical kinematic contract | Candidate (L1, 2026-12-08): repository-local schema and contract tests; not a published interface | `docs/KIC-CANONICAL-KINEMATIC-CONTRACT.md`; `src/jcheng_learning/kinematics/contract.py`; `tests/test_kinematic_contract.py` |
| KIC image-level dedup lineage | Verified (L1, 2026-12-08): 26,127 raw → 25,541 kept, 51/51 episodes match | `evidence/20261208_kic_g12/image_dedup_audit.json` |
| Offline batch dataset QC (`qc plan/decide`, `--qc-selection`) | Verified (L1, 2026-12-10): deterministic plan, decision states, export revalidation and selected-episode enforcement | `src/jcheng_learning/qc.py`; `tests/test_batch_qc.py`; `tests/test_qc_export.py`; `docs/DATASET-QC.md` |
| LeRobot row mapping and measurement provenance | Verified (L1, 2026-12-15): source rows and repeated images preserved, source/native indexes, exact video PTS, transformation history, copied bus evidence rejected; state-derived records unverified for training | `docs/LEROBOT-ROW-MAPPING.md`; `tests/test_own_real_import.py`; `tests/test_legacy_dualarm_import.py` |
| M2 dataset provenance erratum (F2-0004) | Corrected (2026-12-19): `own-real-piper_x-20261129-000004` `truth_source=bus_read` contradicted (measurements copied state); legacy copied-state sample cannot qualify; independent control sample admitted on measurement evidence; old weights/metrics/raw data preserved | [docs/ERRATA.md](docs/ERRATA.md); `docs/KIC-HISTORICAL-DATA-AUDIT.md`; `src/jcheng_learning/provenance.py`; `src/jcheng_learning/validate/engine.py`; `src/jcheng_learning/formal.py`; `tests/test_own_real_import.py`; `tests/test_validate.py`; `tests/test_m2_formal.py` |
| Pinned PiPER session mapping and lineage | Verified (L1, 2026-12-15): `jcheng.piper.session-mapping.v1` with `--session-mapping`/`--mapping-sha256`; generic range table and loose gripper override rejected; DQ-P02 rechecks pin, session links and calibration | `docs/DATA.md`; `src/jcheng_learning/lerobot/session_mapping.py`; `tests/test_own_real_import.py` |
| Own-real LeRobot v3 import (video decode, dedup, measurements) | Verified (L1, 2026-11-29) | `tests/test_own_real_import.py`; [evidence/20261129_m2-formal-entry/](evidence/20261129_m2-formal-entry/README.md) |
| Legacy JCR-MMR-002 dual-arm import (16-dim, two layouts, image dedup) | Verified (L1, 2026-12-02) | `jcr-mmr-002` profile (alias `jcr-mmr-002`); `tests/test_legacy_jcr-mmr-002_import.py`; real 0813 ep0 / 0826 ep74 slices pass; [docs/LEGACY-JCR-MMR-002.md](docs/LEGACY-JCR-MMR-002.md) |
| Owner-Teleop JCR-MMR-002 corpus import (2026-09..11, 468 eps) | Verified (L1, 2026-12-03) | `jcr-mmr-002` 0.2.0 envelope + provenance overrides; 5 native datasets, 468 eps / 295,831 frames, all quality `pass`; [docs/OWNER-TELEOP-JCR-MMR-002.md](docs/OWNER-TELEOP-JCR-MMR-002.md) |
| JCR-MMR-002 offline bottle annotation and dataset QA (`annot` extra) | Verified (L1, 2026-12-05) | `src/jcheng_learning/annot/`; QA v2 (timed other-brand ambiguity, wrist-first verdicts, centre-crop fallback); full 1015 run 41 OK / 0 flags on the same detections; [docs/m4/01-OFFLINE-ANNOT.md](docs/m4/01-OFFLINE-ANNOT.md) |
| HXE E02–E17 historical-experience experiments | Evidence recorded (2026-12-03/04); research only | `runs/historical-experience-utilization/`; no policy-quality or hardware claim |
| Package version policy (`release-policy.yaml`) | Verified (L0, 2026-12-03) | `release-policy.yaml`; `pyproject.toml` is a package source, not a repository version source |
| Formal M2 config, frozen split and dry-run | Verified (L1, 2026-11-29) | `tests/test_m2_formal.py`; `configs/m2/piper-x-own-real-v1.yaml`; [evidence/20261129_m2-formal-entry/](evidence/20261129_m2-formal-entry/README.md) |
| Formal M2 dataset accepted (51 own-real episodes) | Corrected (2026-12-19): structural quality `pass` (0 errors / 0 warnings) only; `truth_source=bus_read` provenance contradicted — legacy copied-state dataset, not independently measured | quality report `evidence/20261129_m2-formal-entry/own-real-piper_x-20261129-000004.quality.json`; [docs/ERRATA.md](docs/ERRATA.md); `docs/KIC-HISTORICAL-DATA-AUDIT.md` |
| Public LeRobot v3 import and export | Verified (L1, 2026-11-26) | pusht 206 eps/25,650 frames; SO-101 50 eps/11,939 frames; exact tabular round-trip |
| Deterministic synthetic conversion | Verified (L1, 2026-11-26) | identical `root_sha256`; image pixel diff 0 |
| 17-case anomaly detection | Verified (L1, 2026-11-26) | `evidence/20261126_m1/anomaly-matrix.json` |
| Formal M2 offline training (own-real, 8000 micro-batches) | Verified (L1, 2026-11-30; dataset provenance corrected 2026-12-19): historical run on legacy copied-state dataset, weights retained | checkpoint `008000`, `model.safetensors` `sha256:29de9ffe…b25ec4`; [evidence/20261130_m2-formal-train/](evidence/20261130_m2-formal-train/README.md); [docs/ERRATA.md](docs/ERRATA.md) |
| Teacher-forced held-out action error (ep_0050, 388 frames) | Verified (L1, 2026-11-30; legacy dataset): MAE 0.1680 rad / RMSE 0.2557 rad, exact rerun; benchmark `inconclusive` (no thresholds) | [evidence/20261130_m2-formal-train/](evidence/20261130_m2-formal-train/README.md); provenance corrected by [docs/ERRATA.md](docs/ERRATA.md) |
| M2 training reproducibility (seed-0 rerun) | Verified (L1, 2026-11-30) | same train-record structure and parameters, bit-identical weights; [evidence/20261130_m2-acceptance/](evidence/20261130_m2-acceptance/README.md) |
| Formal M2 benchmark replay | Inconclusive (L4, 2026-11-30): suite has no thresholds; exit 2 | `evidence/20261130_m2-formal-train/benchmark-report.json` |
| M2 benchmark v2 pre-registration | Complete (2026-11-30): first-step ≤1°; next holdout required | `docs/m2/EVAL-v2.md`; `docs/m2/suites/m2-action-error-v2.yaml` |
| Shadow rollout and train/holdout overfit diagnostics | Verified (L1, 2026-11-30) | feedback MAE 0.462 rad; chunked 0.065→0.253 rad; train/holdout 0.76; diagnostics only, not acceptance; [evidence/20261130_m2-diagnostics/](evidence/20261130_m2-diagnostics/README.md) |
| Policy inference intent (runtime) | Partially verified (L2, 2026-11-30) | Node, contract, adapter smoke and mock closed loop verified; production domain-42 relay deployment, camera-key binding and hardware Unverified; [evidence/20261130_m3-closed-loop/](evidence/20261130_m3-closed-loop/README.md) |
| Hardware behavior | Unverified | No L5 session; M1/M2 never touch a robot |
| KIC physical calibration and 1127-20 provenance | Unverified | No recorder manifest/calibration for `1127-20`; gripper direction and 14-D inter-arm semantics remain inferred/unknown |
| M2.0 rehearsal harness (not a policy) | Verified (L1, 2026-11-26) | `evidence/20261126_m2-rehearsal/`; `evidence/20261126_m2-mve0/` |
| M2 multi-seed stability + suite proposal | Verified (L1, 2026-11-26) | `evidence/20261126_m2-sweep/`; `docs/m2/BENCHMARK-PROPOSAL.md` |

Full report: [ACCEPTANCE.md](ACCEPTANCE.md).

## Related repositories

- [`jcheng-interfaces`](https://github.com/JCHENG-Robotics/jcheng-interfaces) — contract source and hash.
- [`jcheng-system`](https://github.com/JCHENG-Robotics/jcheng-system) — privileged runtime; sole owner of motion and hardware access.
- [`jcheng-perception`](https://github.com/JCHENG-Robotics/jcheng-perception) — advisory perception targets consumed from M3.
- [`jcheng-simulation`](https://github.com/JCHENG-Robotics/jcheng-simulation) — simulation plant and robot catalog reference.
- [`jcheng-teleop`](https://github.com/JCHENG-Robotics/jcheng-teleop) — future episode producer.
- [`jcheng-benchmark`](https://github.com/JCHENG-Robotics/jcheng-benchmark) — independent evaluation from M2.
- [`jcheng-ops`](https://github.com/JCHENG-Robotics/jcheng-ops) — unattended health and watchdogs.
- [`.github`](https://github.com/JCHENG-Robotics/.github) — ecosystem roadmap, changelog, acceptance and the repository taxonomy.

## License

Pending third-party and copyright review; no `LICENSE` file has been added.
Datasets and model artifacts carry their own licenses and are never covered by
this repository's eventual license. See [LICENSE-REVIEW.md](LICENSE-REVIEW.md).
