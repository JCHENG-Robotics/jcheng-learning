# Formal M2 entry — CLI, config and dry-run (2026-11-29)

Status: **L1 offline. No formal training run, no policy and no hardware.**
This record covers the own-real dataset intake and the formal-M2 CLI/config
deployment. It is not a training result and not an acceptance of a policy.

## 1. Environment

| Item | Value |
|---|---|
| Host GPU | NVIDIA GeForce RTX 3060 Laptop, 6 GB |
| Driver / CUDA | 595.99.02 / CUDA 13.2 |
| torch | 2.15.0 |
| lerobot | 0.7.0 |
| av | 15.1.0 |
| Python | 3.12.3 |

The training venv is outside the repository (`UV_PROJECT_ENVIRONMENT`), because
`scripts/check_repo_gate.sh` scans the working tree for large files and broken
links. `lerobot-train`, `jcheng-dataset`, `jcheng-train` and `jcheng-eval` all
resolve in that venv.

## 2. Dataset intake

`own-real-piper_x-20261129-000004` was imported from the Orin PiPER teach
capture with `--source-class own-real --dedup-images`:

| Field | Value |
|---|---|
| `source_class` | `own-real` |
| Profile | `piper_x` 1.1.0 (sha256:52794a8a…) |
| Episodes / frames | 51 / 25,541 |
| Dropped duplicate frames | 586 (`DQ-I08` flags repeated images) |
| State truth | `measured` / `truth_source=bus_read` |
| Measurements | `measurements.jsonl` per episode (`GetBusServoState`) |
| `root_sha256` | `sha256:262318c97331a89ed7161b5d3d438cb4cf4bf4e9c0c6398421739834baf36859` |
| Quality report | `pass`: 0 errors, 0 warnings, 0 inconclusive, `usable_for_training: true`; [report](own-real-piper_x-20261129-000004.quality.json) |

Two earlier imports are not used: `…-000001` and `…-000002` contain the 586
duplicate frames, and `…-000003` predates the timestamp re-timing fix and
validates as `degraded` (`DQ-T04`, 33.334 ms jitter in `ep_0000`; 0 errors,
1 warning, 51 episodes). Its report is kept at
[own-real-piper_x-20261129-000003.quality.json](own-real-piper_x-20261129-000003.quality.json).
None of them is referenced by a config. The unreferenced native directories
were removed from operator storage on 2026-11-30; the archived 000003 report
stays here. `…-000004` re-times kept frames on the nominal 30 fps grid, so its
residual jitter is about 1 ns.

## 3. Frozen split and dry-run

`configs/m2/piper-x-own-real-v1.yaml` pins the id and root hash and freezes:

| Split | Episodes | Frames |
|---|---|---|
| Train | `ep_0000`–`ep_0049` (50) | 25,153 |
| Validation | `ep_0050` (1) | 388 |

Budget: batch 8 × grad-accum 8 (effective 64), 1000 optimizer updates =
8000 micro-batches, seed 0, `lerobot/smolvla_base`.

The dry-run validates the config schema, dataset identity, profile, source
class, root hash and split, and writes nothing:

```bash
jcheng-train formal \
  --config configs/m2/piper-x-own-real-v1.yaml \
  --dataset-root <native-dataset-root> --dry-run
```

Result: `jcheng.m2.train-plan.v1` with `verified: true` (the full SHA256SUMS tree
was re-hashed), 51 episodes / 25,541 frames, split 50/1, `micro_steps=8000`,
exports not created. A wrong `dataset_id`, root hash, profile, source class, a
non-`bus_read` own-real state, or an overlapping or unknown episode is rejected
by `tests/test_m2_formal.py`.

## 4. Gates

| Gate | Command | Result |
|---|---|---|
| Full suite (operator venv) | `uv run --frozen --extra test --extra lerobot --extra video python -m pytest -q tests` | pass, 83 tests |
| Repository gate | `bash scripts/check_repo_gate.sh` | pass |
| Dataset quality | `jcheng-dataset validate <native-dataset-root>` | pass (0 errors, 0 warnings; [report](own-real-piper_x-20261129-000004.quality.json)) |

The own-real video decode and dedup tests need the `video` extra; the CI gate
installs `test` only and those tests skip there. The operator venv exercises
them.

## 5. Not claimed

- No formal training, evaluation or policy exists; the README keeps offline
  training and evaluation at `Unverified`.
- No robot, camera, DDS, lease or motion command was used.
- The quality pass accepts the dataset for the formal entry; it is not a policy,
  success-rate or hardware result.
