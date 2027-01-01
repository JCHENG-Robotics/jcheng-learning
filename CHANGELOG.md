# Changelog

All notable changes to this project are documented here. Format based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); this project follows
[Semantic Versioning](https://semver.org/).

## [Unreleased]

- **2027-01-01 — Test dependency: `pytest` 8.3.4 → 9.0.3** (GHSA-6w46-j5rx-g56g,
  temporary-directory handling). Tests only; no runtime change.

- **2027-01-01 — Security: `pyarrow` 24.0.0 → 26.0.1.** Fixes the critical
  Brotli decoder out-of-bounds write (GHSA-9v8h-qqgm-4m35), reachable when
  reading a Parquet file from an untrusted source. `numpy` 2.2.6 already meets
  the NumPy 2 requirement. Existing environments must be re-synced.

- **2026-12-21 — QC-only admission for state-derived datasets (owner-approved).**
  Separates structural QC export from training admission. Validation summary
  adds `usable_for_qc` (no errors and only `DQ-P07` may be inconclusive);
  `qc plan` and QC `convert` use `usable_for_qc`. `DQ-P07` stays
  `inconclusive` and `usable_for_training=false` for state-derived own-real
  data, formal training still rejects it, and `jcheng/export.json` records
  `truth_source`, `independent_measurement`, `training_admission` and
  `qc_admission` (`qc_only` for this path).

- **2026-12-19 — M2 provenance errata (audit F2-0004).** Corrects the
  `own-real-piper_x-20261129-000004` `truth_source=bus_read` overstatement:
  its `measurements.jsonl` copies state, so zero reconstruction error was
  self-comparison, not independent measurement. The legacy copied-state
  sample cannot obtain independent-measurement qualification (validation
  `DQ-P07` inconclusive; formal M2 admission rejects it); state-derived
  records state `source=lerobot.observation.state`, `independent=false` and
  unknown truth. `truth_source=bus_read` now requires per-episode independent
  measurement records (non-state source, `independent` not false, finite
  `positions_rad` covering the episode) and a genuine control sample is
  admitted on that evidence. Old weights, metrics and raw evidence are
  preserved. See [docs/ERRATA.md](docs/ERRATA.md).

- **2026-12-17 (sync).** Documentation sync through 2026-12-17 records the
  offline PiPER data replay documented in
  [#80](https://github.com/JCHENG-Robotics/jcheng-learning/pull/80): 179
  historical episodes, 115,989 source rows preserved and 4,345 rows recovered,
  with 231,978 RGB pairs and 4,836 camera repeat flags compared by the
  independent reader. Formal training admission remains pending independent
  review, calibration binding and action acknowledgement; physical clock
  synchronization remains unverified. No code, dataset export or policy result
  changed. Local gate: 477 passed, 16 skipped (optional `lerobot`/`av`/`sklearn`
  extras absent).

- **Offline PiPER data replay.** [Learning #78](https://github.com/JCHENG-Robotics/jcheng-learning/pull/78) records a same-platform offline reimport of 179 historical episodes. It preserved 115,989 source rows and recovered 4,345 rows. Formal training admission remains pending independent review, calibration binding and action acknowledgement.

- **2026-12-16 (sync).** Documentation sync through 2026-12-16 covering the
  LeRobot source-row and provenance fix
  ([#78](https://github.com/JCHENG-Robotics/jcheng-learning/pull/78)) and the
  pinned PiPER session-mapping lineage check
  ([#79](https://github.com/JCHENG-Robotics/jcheng-learning/pull/79)). Offline
  only: repository gate 477 passed, 16 skipped (optional extras absent); no
  physical timing, dataset export or training approval.

- **2026-12-15.** PiPER own-real LeRobot imports require a separately pinned
  session mapping document (`jcheng.piper.session-mapping.v1`) supplied with
  `--session-mapping` and `--mapping-sha256`; the generic range table and
  loose gripper override are no longer accepted, and DQ-P02 rechecks the pin,
  session links and calibration. See [docs/DATA.md](docs/DATA.md). Offline
  only; no physical calibration, execution, independent measurement or training
  approval is claimed.

- **2026-12-15.** Own-real PiPER and legacy dual-arm video imports keep
  selected source rows and annotate repeated images per camera. See the
  [row mapping and migration guide](docs/LEROBOT-ROW-MAPPING.md) for timing,
  transformation history and the unverified status of state-derived records.

- **2026-12-10.** Offline batch dataset QC: `jcheng-dataset qc plan` and
  `qc decide` sample a native dataset, evaluate reviewer pass/fail records
  against a declared failure percentage, and export only reviewed passing
  episodes through `convert --qc-selection`. Decision states are `approved`,
  `rejected` and `pending_reviews` (exit 0/1/4). Reviewer identities are
  self-reported and no physical-capture validation is claimed. Adds `qc.py`,
  the CLI/export wiring, 510 lines of tests and `docs/DATASET-QC.md`.

- **2026-12-08.** The [Learning audit](https://github.com/JCHENG-Robotics/jcheng-learning/pull/73) matched 25,541 native states in order and traced 586 skipped frames to image deduplication. Of those frames, 94 had unique states. The canonical kinematic schema remains a candidate.
  - KIC G1: PiPER recorder semantics (`piper_semantics.py`) and a canonical
    1127-20 reconstruction. The reference `RANGE_M100_100` mapping reproduces
    26,033/26,127 raw states at 5-decimal rounding; `1127-20` is valid under it
    (9,600/9,600 frames, 63 beyond the narrower URDF J4 limit) but stays
    INFERRED for lack of a recorder manifest.
  - KIC G1.1: residual audit (25,541/25,541 ordered, 0 unmatched, 0.0 maximum
    residual) and a ten-dataset historical inventory. The 94 unique skipped
    states are dedup, not mapping errors; the 1127-20 provenance was not
    recovered.
  - KIC G1.2: image-level lineage (26,127 raw → 25,541 kept; 492 duplicate and
    94 unique-state drops; 51/51 episode counts match) and canonical
    contract/fixture tests.
  - A repository-local canonical kinematic contract candidate
    (`docs/KIC-CANONICAL-KINEMATIC-CONTRACT.md`) with explicit joint-state,
    limit-layer, gripper, sign/offset and calibration provenance fields. It is
    not a published cross-repository interface and carries no physical
    calibration claim.

- The [offline batch replay](evidence/20261206_dtc/batch_replay.json) covered 51/51 authorised historical episodes (25,541 frames). The [data collection inventory](docs/data-collection-inventory.v1.json) tracks dataset provenance and availability.

- OCU Closure L3 (2026-12-06, offline): read-only historical observation replay
  over the native reader, with deterministic content digest and strict mode
  separation (observation / recorded command / counterfactual-not-implemented).
  One real episode replays at 511/511 frames with a 0.0 state reconstruction
  error. No publisher or motion authority. Adds `jcheng_learning.replay` and
  `scripts/ocu_l3_replay_evidence.py`.

### Added

- `jcheng-dataset qc plan` and `qc decide` for reproducible native dataset
  sampling, episode review and batch decisions. The LeRobot exporter accepts an
  approved decision through `--qc-selection`, revalidates it, and sends only the
  passing reviewed episodes to the writer. [QC workflow](docs/DATASET-QC.md)
- OCU Generation-1 historical-experience utilization (2026-12-06): a native
  dataset inventory and quality summary, leakage-safe episode/time-block/
  near-duplicate split manifests (`jcheng.split_manifest.v1`), and the
  OCU-B01 cross-episode retrieval experiment on the measured PiPER X dataset.
  The experiment is a negative result — zero-order hold beats nearest-state
  retrieval at horizons 1 and 8 — and failure/phase hypotheses are recorded
  NOT_READY for missing labels. No device, DDS, policy or motion path is added.
  See `docs/ocu/B01-HISTORICAL-RETRIEVAL.md` and
  `evidence/20261206_ocu_b01/`.
- `jcheng_learning.evaluate`: unit-consistent action metrics with explicit
  action names and units (`joint_*` in rad, `gripper_*` in m) and per-frame,
  per-dimension evidence so a result can be recomputed independently. Legacy
  mixed-unit fields are preserved and labelled; a separate
  `m2-action-error-unit-v1` suite is added and the frozen
  `m2-action-error-v2` suite is untouched. See `tests/test_eval_units.py`.
- HXE E02–E17 historical-experience experiment evidence (2026-12-03/04):
  active-wrist identity, session-held-out and action evidence, target-visibility
  probes, detector/gallery/backbone comparisons, top-K selection and a BE-WTR
  fallback, with a chronological process record. Research evidence only; no
  policy-quality or hardware claim. See
  `runs/historical-experience-utilization/`.
- `jcheng_learning.lerobot.jcr-mmr-002_bridge` and `lerobot.jcr-mmr-002_runtime`: Phase A of
  the JCR-MMR-002 live runtime — a line-delimited JSON-RPC bridge client and
  `JCR-MMR-002VlaController` (lease/session lifecycle, observation validation, policy
  prediction, B3-order action-chunk projection, submit/ack correlation, fault
  latch, timing samples). Exercised against a test fake bridge; no real bridge,
  robot or motion. See `docs/JCR-MMR-002-LIVE-RUNTIME.md`.
- JCR-MMR-002 Phase B dry run (2026-12-05): the real C++ bridge was run with a fake
  backend (no hardware) and the controller completed hello, lease, session,
  observation validation and a `submit=False` chunk; a second fake-backend run
  with `submit=True` was accepted and cancelled. A real `ckpt_pi05_1003_20000`
  checkpoint was later loaded on CPU with lerobot 0.7.1 against an in-process
  fake bridge and produced a 50-knot chunk. These are dry runs only: no real
  endpoint, camera capture, motion or hardware qualification is claimed.
- `native/session.py`: recording session gate for the native episode store. An
  episode is identified by `(episode_id, consumer_token)`; a sealed but
  unacknowledged episode blocks the next one; recording off keeps the same state
  machine and writes no output; a full buffer fails the episode closed instead of
  truncating it. A state file left in `recording` is reported as `crashed`, and an
  unreadable one as `failed`; both require an explicit `abandon()`, because
  automatic recovery would have to invent events. State is written atomically
  (`jcheng.recording-state.v1`). No dataset schema, manifest or reader behaviour
  changed. `tests/test_recording_session.py` (14 tests). The four rules are
  adopted from the ERCS JCR-MMR-002 event-stream audit, whose own evidence is
  software/simulation only — see `docs/RECORDING-SEMANTICS.md`, which also states
  what this layer does not do (no persistent spool, no multi-consumer arbitration,
  no hardware or replay run).
- `jcheng_learning.lerobot.jcr-mmr-002_media_gateway`: token media-gateway fetcher
  (`JCR-MMR-002MediaGateway`) with reference normalization, size/SHA-256 verification,
  rgb8/z16 decoding, 4xx fail-fast and bounded 5xx/network retries; structurally
  compatible with the `MediaFetcher` callable. See
  `docs/JCR-MMR-002-MEDIA-GATEWAY.md`.
- `jcheng_learning.lerobot.jcr-mmr-002_writer` `attach_media=True`: decode the verified
  media references and attach the camera images to the native frames (all
  required profile cameras must be present); the native dataset is then
  image-capable for the existing native-to-LeRobot export. Without it the
  dataset remains state/action-only.
- `jcheng_learning.lerobot.jcr-mmr-002_media`: media-reference verification
  (`MediaFetcher`, `LocalMediaFetcher`, `MappingMediaFetcher`,
  `collect_media_refs`, `verify_media`) with size/SHA-256 checks; the writer
  accepts an optional fetcher and records the verification report. See
  `docs/JCR-MMR-002-EVENTS.md`.
- `jcheng_learning.lerobot.jcr-mmr-002_writer`: native writer + retry record for a
  projected JCR-MMR-002 episode (`write_sealed_episode`): atomic temp/rename,
  `started`/`converted`/`failed` record with conversion identity, idempotent
  reuse and target protection; state/action-only (no media bytes). See
  `docs/JCR-MMR-002-EVENTS.md`.
- `jcheng_learning.inference.jcr-mmr-002_metrics`: bounded, in-memory JCR-MMR-002 inference
  latency/freshness window (`JCR-MMR-002InferenceSample`, `JCR-MMR-002InferenceMetrics`) with
  p50/p95/p99 per stage, rejection rate and refusal counters; standard library
  only. See `docs/JCR-MMR-002-INFERENCE-METRICS.md`.
- `jcheng_learning.lerobot.jcr-mmr-002_policy`: pure policy I/O adapters
  (`policy_features`, `bridge_state_vector`, `observation_from_frame`,
  `action_chunk_from_canonical`) in the ecosystem `L7, LG, R7, RG` order,
  producing `ercs.crosslayer.action_chunk.v1`; no torch/lerobot import and no
  device or admission side effects. See `docs/JCR-MMR-002-POLICY-IO.md`.
- `jcheng_learning.inference.jcr-mmr-002_loader`: `load_jcr-mmr-002_policy_runner` validates a
  JCR-MMR-002 checkpoint (16-D normalizer, B3 action order) before loading, corrects
  only the in-memory feature shapes, and builds a lerobot 0.7.1
  `PolicyRunner` with B3-order features; lerobot is imported lazily. See
  `docs/JCR-MMR-002-POLICY-IO.md`.
- `jcheng_learning.lerobot.jcr-mmr-002_journal`: durable JCR-MMR-002 event journal
  (`JCR-MMR-002EventJournal`, `JCR-MMR-002JsonLineTransport`, `record_episode`) with contiguous
  sequence validation, fsync-before-ACK ordering, pending-ACK state, crash tail
  repair and COMPLETE/INCOMPLETE manifests; transport-agnostic, and
  `record_episode` composes enable/during/finish/disable so a failed or
  timed-out episode always disables the stream; `during` runs the live
  controller loop while the stream records and a failure marks the journal
  INCOMPLETE. See `docs/JCR-MMR-002-EVENT-STREAM.md`.
- `jcheng_learning.lerobot.jcr-mmr-002_conversion`: conversion pre-flight
  (`validate_projection`, `projection_digest`, `conversion_plan`) with a
  deterministic `conversion_id`, source hashes, feature names and unique media
  requirements; no dataset writes. See `docs/JCR-MMR-002-EVENTS.md`.
- `jcheng_learning.lerobot.jcr-mmr-002_projection`: sealed JCR-MMR-002 episode projection
  (`load_sealed_episode`, `project_episode`) with command hold, teleop-hand
  gripper lane, ecosystem-order frames and nearest media-reference metadata;
  no dataset write or media decode. See `docs/JCR-MMR-002-EVENTS.md`.
- `jcheng_learning.lerobot.jcr-mmr-002_events`: pure sealed-event 16-D projection
  (`state_vector`, `action_vector`, `event_to_frame`) from the B3 event fields
  to the ecosystem `L7, LG, R7, RG` order; no media/dataset side effects. See
  `docs/JCR-MMR-002-EVENTS.md`.
- `jcheng_learning.inference.jcr-mmr-002_checkpoint`: read-only JCR-MMR-002 checkpoint metadata
  validation (normalizer 16/16, B3 action order, in-memory feature-correction
  flag) using only JSON and the safetensors header; no torch/lerobot.
- `jcheng_learning.jcr-mmr-002_order`: pure 16-D B3/ecosystem order permutation and
  checkpoint-name validation (`b3_to_ecosystem`, `ecosystem_to_b3`,
  `validate_b3_action_names`); no lerobot/torch dependency. See
  `docs/JCR-MMR-002-ACTION-ORDER.md`.
- `jcheng-dataset annot {annotate,assemble,qa,audit}`: the JCR-MMR-002 annotation and QA
  entry points are wired into the dataset CLI with lazy imports, so a base
  install never imports torch/ultralytics. `annot audit` is the read-only audit
  port (dataset root, annotation dir, brands, fps and the 1012-calibrated image
  constants are parameterized).
- Optional `annot` extra: JCR-MMR-002 offline bottle annotation and dataset QA
  (`jcheng_learning.annot`). Reads a LeRobot v3 root; no weights or datasets in
  git; Ultralytics YOLO-World is AGPL-3.0 and opt-in. See
  `docs/m4/01-OFFLINE-ANNOT.md`.

### Changed

- The `lerobot` and `training` extras pin upstream `huggingface/lerobot`
  commit `712d75a8` (version 0.7.1, the B3 `lerobot-jcr-mmr-002` fork base) instead of
  the PyPI 0.7.0 wheel; PyPI has no 0.7.1 release. `uv.lock` records the git
  source, so installs stay reproducible without vendoring the fork.
- Legacy JCR-MMR-002 import accepts B3 `lerobot-jcr-mmr-002` `.pos` feature names (the suffix
  is stripped before semantic-name mapping); B3-exported datasets import
  directly, while checkpoints still need the `jcr-mmr-002_order` permutation.
- JCR-MMR-002 conversion media validation accepts `capture_timestamp_ns=0` (zero is a
  valid capture timestamp and is no longer rejected as missing).
- `annot qa` v2: other-brand ambiguity requires a timed disappearance inside
  `drop_match_tol_s` (end-window absence alone is occlusion); the task brand's
  front drop time is a `drop_time_in_tol` diagnostic; the wrist decides
  OK/low/unverified (`wrist_advisory_conf`, plus a per-brand
  `wrist_check_conf_by_brand` override; glass/fanta use 0.2). A centre-crop
  fallback classifies the close-event wrist centre with the existing DINOv2
  refs when YOLO has no target box. Full 1015: 41 OK / 0 flags (YOLO-only was
  36/5; the five zero-detection episodes are verified by the centre crop).
  Close-up reference crops and a low-conf wrist pass were evaluated and
  rejected.
- `annot audit` readiness labels are dataset-driven (episode/arm counts and
  complete brand-arm combinations instead of the 1012 constants), and partial
  runs without a complete start/end window skip the affected sections instead
  of raising.
- Added `release-policy.yaml`: the installed package version deliberately trails
  the repository `VERSION`, so `pyproject.toml` is declared a package source
  rather than a repository version source (REVR-01 B-18).

## [0.3.0] — 2026-12-03

### Added

- Owner-Teleop JCR-MMR-002 corpus import (A18, 2026-12-03): the 2026-09..11
  `owner-teleop_pipeline` corpus reuses `jcr-mmr-002` and `import-legacy-jcr-mmr-002`;
  `--origin-catalog`, `--source-revision` and `--calibration-source` were
  added so A18 provenance does not inherit the A17 defaults. 5 native
  datasets, 468 eps / 295,831 frames, all quality `pass`;
  `docs/OWNER-TELEOP-JCR-MMR-002.md`, 3 new tests.

### Changed

- `jcr-mmr-002` 0.2.0: widened five joint bounds outward to cover the A18
  observed teleop envelope (left j6/j7, right j2/j5/j6); data bounds only, the
  runtime still clamps to `hardware.conf`.
- `DQ-V06` uses the full range (1.0) as the action-jump threshold for
  normalized joints; revolute joints keep 0.5 × range. A normalized gripper
  closing 0.5–0.6 per frame is ordinary actuation, not a discontinuity.

- Legacy JCR-MMR-002 dual-arm import (A17, 2026-12-02): the `jcr-mmr-002` (alias
  `jcr-mmr-002`) 16-dim
  profile (14 joints + two normalized grippers), `import-legacy-jcr-mmr-002` CLI and
  `lerobot/legacy_jcr-mmr-002.py`. It normalises both 2026-08/09 name/layout variants
  (`arm_left_joint_01` interleaved and `left_arm_joint_1` grouped) by semantic
  name, declares `commanded`/`command_cache` truth, and optionally decodes the
  three AV1 streams with duplicate-image dedup. 7 tests; real 0813 ep0 and
  0826 ep74 slices pass validation. `docs/LEGACY-JCR-MMR-002.md`.
- Observation-bound refill envelope (R8b, 2026-12-02):
  `jcheng_learning.refill` adds `RefillEnvelope` (`observation_id`,
  `event_generation`, `observation_stamp_ns`, `horizon_ms`, `steps`,
  `continuous_refill`), a `RefillProducer` that increments the generation only
  for a new observation, and `reconcile()` for the accepted-subset ACK
  (stale generation, foreign observation, over-acceptance). 10 offline tests;
  no model load, DDS, lease or device. `docs/refill.md`.
- `jcheng_learning.lerobot.jcr-mmr-002_stream.JCR-MMR-002JsonLineClient` (D15, 2026-12-02): a
  Unix JSON-line bridge adapter for the canonical event stream
  (`enable/disable/read/ack/status`). It implements the `EventStreamClient`
  seam and plugs into `EventStreamRecorder`; 11 fake-bridge tests including an
  end-to-end recorder round-trip. The JCR-MMR-002 Native IPC bridge itself is not
  implemented and nothing connects to the robot. `docs/jcr-mmr-002-stream-adapter.md`.
- `jcheng_learning.lerobot.event_stream` (D15, 2026-12-02): a ROS-free
  canonical episode event-stream consumer ported from A16 / ERCS S1–S2.
  Strict `+1` sequences, idempotent duplicates, `fsync`-before-ACK, atomic
  pending/confirmed state, partial-tail repair, append-crash re-ACK, remote-ACK
  reconciliation and Dataset-OFF journal-only mode. 14 mock-transport tests;
  no JCR-MMR-002 connection, no ROS, no motion authority. `docs/event-stream.md`.
- `evidence/20261130_m3-closed-loop/`: the first mock closed loop
  (2026-11-30, L2) — sim mock plant (domain 43) → system runtime (domain 42,
  sim bridge) → this node with the formal checkpoint and `ep_0050` frames →
  system `SkillIntake`. 16 intents produced 85 bounded `JOINT_STEP` records,
  all `COMPLETED` and `bus_verified`, with no `stale_observation` refusal and
  a clean node shutdown. Mock only; not a policy-quality or hardware claim.
- Three node tests for the executor behavior: subscriptions keep running while
  the policy blocks, tick callbacks never overlap, and a shutdown during an
  inference drops the intent instead of publishing on a dead context.
- `scripts/smoke_skill_adapter.py` + `evidence/20261130_m3-adapter-smoke/`:
  the runtime SmolVLA adapter on the formal checkpoint and one held-out frame
  (chunk `(50, 7)`, MAE 0.0628 rad, 927 MiB). Offline, one frame; not an
  evaluation or acceptance.
- `jcheng_learning.inference.build_skill_intent`: maps a core proposal to the
  `jcheng_interfaces/msg/SkillIntent.msg` body (arm joints flattened per step,
  per-step gripper, model/profile hashes, observation stamp). It imports no ROS
  or interfaces package, so it is testable before the v0.5.0 tag; 18 tests.
- `docs/m3/01-NODE.md`: the Jazzy thin-wrapper design, the fail-closed behavior
  and the post-tag `capability.yaml`/pin changes.

### Fixed

- M2 profile calibration (2026-11-30): `piper_x` profile 1.1.0 now carries the
  two capture cameras with the 2026-11-30 calibration ids
  (`calib_piper_top_20261130`, `calib_flange_left_wrist_20261130`) and uses the
  firmware command envelope (j4 ±100°, j5 ±70°, j6 ±120°) instead of the
  narrower/wider URDF limits that rejected valid own-real data. The formal M2
  config, own-real importer and tests follow; no policy or hardware change.

### Changed

- M2 setup instructions now install the `training` extra; without it
  `lerobot-train` aborts on `accelerate` and then `transformers`.
- `jcheng-eval` now takes an explicit `teacher` / `rollout` subcommand. The
  historical flat form (`jcheng-eval --checkpoint ...`) still routes to
  `teacher`, so recorded commands keep working.
- Adopted `jcheng-interfaces` v0.5.0 (2026-11-30): the capability pin moves to
  `>=0.5,<0.6` with contract hash `sha256:d2185f40…e972027`, adding the
  `SkillIntent` message. The manifest stays `offline` with an empty runtime;
  the node PR enables it. No code or runtime change in this step.
- Adopted `jcheng-interfaces` v0.3.0 (2026-11-29): the capability pin moves to
  `>=0.3,<0.4` with contract hash `sha256:8bc92d…`, and the contract tests and
  `version.py` constants follow. No code or runtime change.
- Documentation sync (2026-11-30): README, ROADMAP and ACCEPTANCE now record
  the v0.3.0 pin, the M2.0 rehearsal status, the M3 Jazzy wrapper plan and the
  2026-11-27 isolated regression baseline (68 tests). No code or evidence
  change.
- The planned M3 inference wrapper is documented as ROS 2 Jazzy on the
  laptop/container, matching the default host toolchain. The ArmPi robot
  runtime remains Humble and is not the M3 inference target.

### Added

- M2 benchmark v2 pre-registration (2026-11-30): `jcheng-eval` sample rows now
  carry `action_mae_first_step_rad`, and `m2-action-error-v2` gates the next
  holdout on the first-step mean MAE ≤1° (`0.017453 rad`). The threshold
  derives from the declared shelf-slot geometry, not from the 2026-11-30
  result; the suite must not be used to re-score that data.
- M2 acceptance record (2026-11-30): `ACCEPTANCE.md`, `ROADMAP.md` and both
  READMEs now cover the formal run, its seed-0 reproducibility rerun and the
  benchmark replay. Evidence is under `evidence/20261130_m2-acceptance/`.
- Seed-0 reproducibility rerun of the formal 8000-micro-batch run: the
  train-record structure, config, dataset, split, export hashes and training
  parameters match the first run, and all checkpoint weights and processor
  files are bit-identical (`train_config.json` differs only by output path and
  time).
- Machine-readable M2 acceptance report
  (`evidence/20261130_m2-acceptance/acceptance-report.json`), validated against
  `acceptance-report.v1.schema.json`.
- M2 shadow-rollout diagnostics: `jcheng-eval rollout` replays a recorded
  episode with (a) the predicted action fed back as the next state
  (`feedback`) and (b) open-loop chunks re-anchored at every boundary
  (`chunked`), emitting `jcheng.m2.rollout.v1` plus per-step JSONL. It is a
  diagnostic under `docs/m2/DIAGNOSTICS.md`, not the frozen EVAL.md metric.
- Teacher-forced diagnostics: `--split train|held_out` and
  `--sample-mode sequential|uniform`, padding-aware `action_mae_valid` /
  `action_rmse_valid` / `per_dim_mae_valid` fields and a `mae_by_step` curve.
  The original `action_mae` / `action_rmse` definitions are unchanged, so a
  rerun stays comparable with the 2026-11-30 formal record.
- M2 diagnostic evidence (2026-11-30): shadow rollout and the training-split
  overfitting control in `evidence/20261130_m2-diagnostics/`.
- Own-real LeRobot v3 import: `jcheng-dataset import --source-class own-real`
  decodes `videos/` streams with the optional `av` extra, converts
  plugin-normalised `m100_100` joints to rad and the gripper to metres, writes
  a per-episode `measurements.jsonl` (`GetBusServoState`), and records the
  operator session, authorization reference, license and calibration.
  `--dedup-images` drops frames whose images repeat a kept frame.
- `piper_x` adapter profile 1.1.0: firmware command envelope for j4/j5/j6 and
  the `top` / `left_wrist` capture cameras.
- Episode-subset export: `jcheng-dataset convert --episodes` and
  `export_native_dataset(episodes=..., repo_id=...)`; unknown, duplicate or
  empty selections are rejected.
- Formal M2 entry: `jcheng-train formal` with `jcheng.m2.train-config.v1`.
  The config pins the dataset id and root hash and freezes the train and
  validation episode lists. The runner refuses a mismatch, exports both splits
  to LeRobot v3 and writes a train record with the config hash, split, exports
  and checkpoint hashes. `--dry-run` validates without exporting or training.
- `training` extra: `lerobot[training]==0.7.0`, which supplies `accelerate` and
  the rest of the official training stack. Without it `lerobot-train` aborts at
  import after the exports are already written.
- `jcheng-train formal --reuse-exports`: resume after a failed training step by
  adopting existing exports, but only when their sidecars and LeRobot metadata
  match the pinned dataset, split, mode and repo id; the train record marks the
  run with `exports.reused`.
- M2 formal training evidence (2026-11-30): `own-real-piper_x-20261129-000004`,
  8000 micro-batches at grad-accum 8, seed 0, final checkpoint `008000`;
  held-out `action_mae 0.1680 rad` / `action_rmse 0.2557 rad` over all 388
  frames. The benchmark verdict is `inconclusive` (no thresholds registered);
  no policy-quality or hardware claim. See
  `evidence/20261130_m2-formal-train/`.
- `configs/m2/piper-x-own-real-v1.yaml`: 50 training episodes plus `ep_0050`
  as the held-out episode over `own-real-piper_x-20261129-000004`, a dedup
  import whose kept frames are re-timed on the 30 fps grid.
- M3 ROS-free inference core (`jcheng_learning.inference`): a fail-closed
  proposal path with a pinned-artifact check, observation freshness and
  measured-truth requirements, rate limiting, profile joint/gripper bounds and
  a per-step guard. Refusals carry stable reason codes; the proposal is a
  50-step absolute-joint chunk, not a trajectory or a command. 32 tests; see
  `docs/m3/00-PLAN.md`.
- `jcheng_learning.inference.build_skill_intent`: maps a core proposal to the
  `jcheng_interfaces/msg/SkillIntent.msg` body (arm joints flattened per step,
  per-step gripper, model/profile hashes, observation stamp); 18 tests.
- M3 Jazzy inference node (`ros2_ws/src/jcheng_learning_inference`): subscribes
  to `/jcheng/telemetry/state` and the two compressed camera relays, runs the
  ROS-free core through the SmolVLA adapter, and publishes a bounded
  `SkillIntent` on `/jcheng/intent/skill` (domain 42, best effort depth 1). It
  holds no lease, opens no device and enables no motion. A `ros-jazzy` CI job
  builds `jcheng-interfaces` v0.5.0 and runs the node and observation tests.
- `docs/m3/00-PLAN.md` and `docs/m3/01-NODE.md`: the inference plan, the node
  design, the fail-closed matrix and the enablement sequence.
- Isolated regression baseline: `uv sync --frozen --extra test` in a venv
  outside the repository, pyarrow 24.0.0 and 68 tests passed. The host
  interpreter had no project dependencies; no `pyproject.toml` or `uv.lock`
  change and no system-Python install. See `docs/REGRESSION-20261127.md`.
- M2.0 rehearsal harness: `jcheng-train` wraps the official `lerobot-train`,
  `jcheng-eval` computes teacher-forced action error, and the policy card
  records checkpoint hashes and limitations.
- MVE-0 evidence: SmolVLA batch 8 fits the 6 GB GPU; batch 16 OOM.
- M2.0 rehearsal evidence: 20 steps on synthetic ArmPi, offline MAE/RMSE,
  policy card. No hardware and no policy-quality claim.
- M2 multi-seed stability sweep (0/1/2) with a fixed evaluation seed and
  per-sample JSONL.
- Draft benchmark suites (`m2-rehearsal-action-error-v1`,
  `m2-action-error-v1`) and a benchmark handoff proposal; benchmark repository
  is not modified.
- Gradient-accumulation rehearsal: batch 8 × 8 (effective 64), 20 optimizer
  updates = 160 micro-batches; `jcheng-train` now records both counts and
  accepts `--updates`.

### Changed

- `capability.yaml` moves to `safety.class: intent_source` with scopes
  `[arm, gripper]`, `max_rate_hz: 5`, `deadman_ms: 500` and the domain-42
  runtime topics. `hardware_access` stays `none`; the system lease, deadman,
  limits and stop latch still decide.
- Adopted `jcheng-interfaces` v0.5.0 (2026-11-30): the capability pin moves to
  `>=0.5,<0.6` with contract hash `sha256:d2185f40…e972027`, adding the
  `SkillIntent` message.
- Adopted `jcheng-interfaces` v0.3.0 (2026-11-29): the capability pin moves to
  `>=0.3,<0.4` with contract hash `sha256:8bc92d…`, and the contract tests and
  `version.py` constants follow. No code or runtime change.
- Documentation sync (2026-11-30): README, ROADMAP and ACCEPTANCE now record
  the v0.5.0 pin, the M2.0 rehearsal status and the 2026-11-27 isolated
  regression baseline (68 tests). No code or evidence change.
- The M3 inference wrapper is documented as ROS 2 Jazzy on the
  laptop/container, matching the default host toolchain. The ArmPi robot
  runtime remains Humble and is not the M3 inference target.

### Fixed

- Inference node executor (2026-11-30): the node used single-threaded
  `rclpy.spin`, so a 0.3–0.8 s policy call starved the observation
  subscriptions, produced `stale_observation` refusals and could publish into a
  context that SIGINT had already shut down. It now runs a two-thread
  `MultiThreadedExecutor` with separate callback groups, a consistent snapshot
  lock, a non-blocking tick lock (no overlapping inferences) and guarded
  shutdown/publish paths. The timer group is reentrant: a mutually exclusive
  timer stays ready while its group is busy, so the other executor thread
  spins and starves the inference thread.
- The two `--reuse-exports` tests now skip when the optional `lerobot` extra is
  absent (the same pattern as the `av` tests), so the test-extra repository gate
  and CI run without the GPU stack instead of failing on an import.

## [0.2.0] — 2026-11-26

### Added

- Native dataset contract (`jcheng.dataset.v1`, `jcheng.episode.v1`,
  `jcheng.provenance.v1`) with immutable `dataset_id`, `SHA256SUMS`,
  per-stream timestamps, commanded/measured separation and source classes.
- Native reader/writer, deterministic synthetic generator and `jcheng-dataset`
  CLI (`synth`, `inspect`, `validate`, `stats`, `report`, `import`, `convert`,
  `hash`).
- Robot profiles for ArmPi Ultra, Gate-2, Piper X, SO-101 (import only),
  PushT 2D and a probe fixture.
- `DQ-*` validator, quality report schema and Markdown renderer.
- LeRobot Dataset v3.0 reader and importer (pyarrow, no torch) and an exporter
  using the official `LeRobotDataset` writer.
- M1 evidence: synthetic determinism, pusht and SO-101 round-trips, 17-case
  anomaly matrix.

### Changed

- Version `0.1.0` → `0.2.0`.
- `README.md` / `README.zh-CN.md` now describe the M1 offline infrastructure.
- Repository gate runs tests in a locked `uv` environment outside the tree.

### Verified

- 65 unit/integration tests pass; 4 no-hardware tests pass; M0 regression passes.
- pusht 206 eps / 25,650 frames and SO-101 50 eps / 11,939 frames import with
  exact state/action values.
- Synthetic image round-trip has pixel diff 0; 17 injected anomalies are
  detected. See `evidence/20261126_m1/`.

## [0.1.0] — 2026-11-26

### Added

- Initial repository scaffold: bilingual documentation set, admission manifest,
  repository gate, no-hardware static scan and `learning-gate` CI.
- Offline-first boundary for datasets, training runs, model artifacts and a
  future skill-intent surface. No runtime node, no policy and no hardware
  access.
- Organization documentation set: `README.md`, `README.zh-CN.md`, `ROADMAP.md`,
  `ACCEPTANCE.md` and this changelog.
