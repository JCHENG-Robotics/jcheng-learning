# Changelog

All notable changes to this project are documented here. Format based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); this project follows
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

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
