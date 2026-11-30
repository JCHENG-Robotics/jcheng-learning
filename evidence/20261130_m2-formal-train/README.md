# M2 formal training — own-real PiPER X (2026-11-30)

Status: **L1 offline GPU. Formal M2 training completed; policy quality
`inconclusive`.** This is an offline action-error record, not a success rate,
not an acceptance and not a hardware claim. Weights live outside the repository
(`/opt/jcheng/models/m2-formal-piper-x-v1-20261130/`).

## 1. Scope

- Pre-registered config `configs/m2/piper-x-own-real-v1.yaml`
  (`jcheng.m2.train-config.v1`, sha256 `526c8ff4…`), dataset
  `own-real-piper_x-20261129-000004`, split ep_0000–0049 / ep_0050.
- Budget: 1000 optimizer updates × grad-accum 8 = 8000 micro-batches, batch 8
  (effective 64), seed 0, `save_freq` 2000.
- `lerobot/smolvla_base` on the RTX 3060 Laptop 6 GB host.
- Teacher-forced action-error evaluation on the held-out episode
  (`docs/m2/EVAL.md` v1, frozen 2026-11-26).
- No robot, camera, DDS, lease, `ExecuteMotion` or motion path was used.

## 1.1 Gates

| Gate | Result | Evidence |
|---|---|---|
| Unit/integration tests | 85 passed | [pytest.txt](pytest.txt) |
| Repository gate | pass | [gate.txt](gate.txt) |

## 2. Environment

| Item | Value |
|---|---|
| Host GPU | NVIDIA GeForce RTX 3060 Laptop, 6144 MiB, driver 595.99.02 |
| torch | 2.15.0+cu132 |
| lerobot | 0.7.0 (extras `training,smolvla,dataset`) |
| transformers | 5.22.2 |
| accelerate | 1.16.0 |
| trackio | 0.45.1 |
| datasets / torchcodec | 5.2.0 / 0.17.0 |
| Python | 3.12.3 |
| venv | `~/.cache/jcheng-learning/venv` (outside the repository) |
| HF mode | `HF_HUB_OFFLINE=1`; base weights cached (`snapshots/5e8d12a6…`) |

The `training` extra is part of `pyproject.toml` and `uv.lock`
(`lerobot[training,smolvla]==0.7.0`). Without it `lerobot-train` aborts on
`accelerate` and then `transformers` before the first optimizer step.

## 3. Data

Native dataset pin (`dataset.yaml` + SHA256SUMS): `own-real-piper_x-20261129-000004`,
`root_sha256 = sha256:262318c97331a89ed7161b5d3d438cb4cf4bf4e9c0c6398421739834baf36859`
(51 episodes / 25,541 frames, `own-real`, `truth_source=bus_read`).

| Split | LeRobot export | Episodes / frames | `meta/info.json` SHA-256 |
|---|---|---|---|
| Train | `~/datasets/jcheng-work/m2-formal-20261130/lerobot-train` | 50 / 25,153 | `f3cb42499ccc99aaf73778794a94a0865b3e930632d8a1a3bfff614263bf0cd9` |
| Validation | `~/datasets/jcheng-work/m2-formal-20261130/lerobot-val` | 1 / 388 | `7756072a377f28fa19e7e4816a35c3d5db2f28fa8682a3556c32980af33a6276` |

Exports were produced in attempt 1 and reused in attempts 2–3 via
`jcheng-train formal --reuse-exports`; all three train records carry the same
export `info_sha256` values. The reuse path re-validates the export sidecar
(dataset id, native root hash, split list, mode, repo id) and the LeRobot
counts before adopting a tree, and records `exports.reused`.

## 4. Attempts

| Attempt | Result | Duration | Cause |
|---|---|---|---|
| 1 | `fail` | 6.657 s | `ImportError: accelerate is required` — the venv only had `lerobot[dataset]`. Exports finished; no optimizer step ran. |
| 2 | `fail` | 54.088 s | `ImportError: transformers is required` — `lerobot[smolvla]` was not installed. Dataset and policy creation started; no optimizer step ran. |
| 3 | `pass` | 6498.117 s | Full 8000 micro-batches; final checkpoint written. |

Failed records and logs are preserved verbatim under
[attempt1-accelerate/](attempt1-accelerate/) and
[attempt2-smolvla/](attempt2-smolvla/). Fixes made between attempts:
`pyproject.toml` training extra, `uv.lock` regeneration, pinned installs from a
PyPI mirror (the official CDN stalled), and `HF_HUB_OFFLINE=1` (Hub metadata
calls stall; the base weights are cached locally).

## 5. Training result

- Command and full run record: [train-record.json](train-record.json);
  log: [train.log](train.log).
- 8000 micro-batches / 1000 optimizer updates at 1.23 micro-batch/s
  (duration 6498.117 s ≈ 1 h 48 min).
- Last logged micro-batch loss `0.109` (first logged loss `1.441`); peak
  reported memory `3.80 GB` (6 GB card).
- Checkpoints: `002000` (10:04), `004000` (10:31), `006000` (10:58),
  `008000` (11:24); `last -> 008000`.
- Final checkpoint:
  `/opt/jcheng/models/m2-formal-piper-x-v1-20261130/checkpoints/008000/pretrained_model`
  with 10 hashed files. `model.safetensors` SHA-256:
  `sha256:29de9ffe7a402e113b93d0ac3a0a1452f215b497c5c1067f4f9dfcf355b25ec4`.
- Policy card: [policy-card.json](policy-card.json).

Training loss is a training signal only; it is not an evaluation result.

## 6. Evaluation result

Teacher-forced action error over the whole held-out episode (388 frames, all
with a 50-step action chunk), seed 0, checkpoint above:

| Metric | Value |
|---|---|
| `action_mae` | `0.1680` rad |
| `action_rmse` (mean of per-frame RMSE) | `0.2557` rad |
| `n_samples` | 388 |
| `chunk_size` | 50 |
| `action_dim` | 7 |
| `per_dim_mae` | `[0.0492, 0.3376, 0.2941, 0.1808, 0.0671, 0.2298, 0.0175]` rad |

- Report: [eval.json](eval.json) (`jcheng.m2.eval.v1`).
- Per-frame rows: [samples.jsonl](samples.jsonl) (one row per held-out frame,
  follows `docs/m2/suites/m2-action-error-v1.yaml`).
- `m2-action-error-v1` registers **no thresholds**, so the benchmark verdict
  for this checkpoint is `inconclusive`, not `pass`. The metric above is a
  learning-side record only.

### 6.1 Benchmark harness run

`jcheng-benchmark run` (harness unmodified) consumed the suite spec and
`samples.jsonl` on 2026-11-30. It reports `result: inconclusive` ("suite
declares no thresholds; the result is informational") and adds the
distribution:

| Metric | mean | p50 | p95 | max |
|---|---|---|---|---|
| `action_mae_rad` | 0.1680 | 0.1199 | 0.5563 | 0.7383 |
| `action_rmse_rad` | 0.2557 | 0.1916 | 0.8035 | 0.9896 |

The p95 tail (~0.56 rad MAE) is much larger than the mean, so the mean alone
would overstate the policy. See [benchmark-report.json](benchmark-report.json)
and [benchmark-report.md](benchmark-report.md); the report records the dataset
and suite SHA-256, the operator and the host. Thresholds were never registered,
so this run cannot become an acceptance — it is informational by design.

## 7. Limitations

- One operator, one PiPER X cell, one temporal holdout episode; no cross-cell
  or cross-robot claim.
- Teacher-forced offline error only; no closed-loop control, success rate,
  safety, torque or hardware behavior claim. Hardware validation is explicitly
  out of scope for M2.
- The run's train record has `git_dirty: true`: it executed from commit
  `5a17daf` plus the working-tree changes that introduced the training extra
  and `--reuse-exports`. Those changes are committed with this evidence
  directory, so the recorded code is traceable.
- Dataset and exports are not in the repository; only summaries, hashes and
  logs are checked in.

## 8. File index

| File | Content |
|---|---|
| `train-record.json` / `train.stdout.json` | Run record and the CLI stdout copy |
| `train.log` | Full `lerobot-train` log (8000 micro-batches) |
| `policy-card.json` | Checkpoint hashes, dataset pin, metrics, limitations |
| `eval.json` / `samples.jsonl` | Evaluation report and per-frame rows |
| `benchmark-report.json` / `.md` | `jcheng-benchmark` run (inconclusive, informational) |
| `attempt1-accelerate/`, `attempt2-smolvla/` | Failed-attempt records and logs |
| `pytest.txt`, `gate.txt` | Test suite and repository gate output |
| `SHA256SUMS` | Hashes of the files above |
