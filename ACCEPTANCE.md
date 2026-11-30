# Acceptance report — jcheng-learning

> Status: **pass (L1)** as of 2026-11-30 for v0.2.0, M1 scope, with the
> `jcheng-interfaces` v0.5.0 pin. Post-M1 M2.0 rehearsal, the multi-seed sweep
> and the isolated 68-test regression baseline are L1 recordings, not a policy
> or hardware acceptance. The M3 ROS-free core, `SkillIntent` contract and
> Jazzy node exist; the node publishes intent with no consumer or hardware
> path.
> Operator: JerichoCheng. Reviewer: pending.
> Scope: offline dataset schema, native store, validator, CLI, LeRobot v3
> reader/importer/exporter, synthetic generator, M2.0 rehearsal harness and
> evidence.
> No policy, device or motion command exists; the M3 node publishes intent
> only.
> No robot was contacted.

## 1. Gates

| Gate | Command | Level | Result | Evidence |
|---|---|---|---|---|
| Repository gate | `bash scripts/check_repo_gate.sh` | L0 | pass | `evidence/20261126_m1/gate.txt` |
| Unit/integration tests | `uv run --frozen --extra test python -m pytest -q` | L1 | pass (68 tests, 2026-11-30; 65 at the M1 snapshot) | `evidence/20261126_m1/pytest.txt`; `docs/REGRESSION-20261127.md` |
| Isolated regression baseline | `uv sync --frozen --extra test` in a `/tmp` venv, then `python -m pytest` + gate | L0/L1 | pass (68 tests, gate OK, 2026-11-27) | `docs/REGRESSION-20261127.md`; `evidence/20261127_regression/summary.txt` |
| Contract pin (v0.3.0) | `pytest tests/test_contract.py` | L0 | pass | `capability.yaml`; `tests/test_contract.py` |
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
| The capability pin and contract hash match interfaces v0.3.0 | L0 | `tests/test_contract.py`; `capability.yaml` |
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

Three M2 harness tests were added after this M1 snapshot (current suite: 68).
They exercise the `jcheng-train`/`jcheng-eval` modules without torch and are not
an M1 claim. The M1 counts above remain the 2026-11-26 snapshot.

The 2026-11-27 isolated regression run reproduces the current 68 tests and the
gate on Python 3.12.3; it adds no M1 or policy claim. The 2026-11-29 v0.3.0 pin
is a manifest/test change only. The 2026-11-30 v0.5.0 repin adds the
`SkillIntent` contract; it is also a manifest/test change only, and the
capability stays `offline` until the node PR enables it.

## 5. Sign-off

| Role | Name | Date |
|---|---|---|
| Operator | JerichoCheng | 2026-11-30 |
| Reviewer | pending | — |

## 6. Machine-readable report

None. The M1 quality reports validate against
`src/jcheng_learning/schemas/jcheng.dataset-quality-report.v1.schema.json` and
are stored under `evidence/20261126_m1/`. When an ecosystem acceptance report is
produced, it must validate against
`jcheng-interfaces/schemas/acceptance-report.v1.schema.json`.
