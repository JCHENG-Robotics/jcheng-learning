# M2 acceptance — offline training and evaluation (2026-11-30)

Status: **inconclusive**. The dataset admission, formal training,
reproducibility and artifact-hash gates pass at L1. The formal policy-quality
gate is `inconclusive` because `m2-action-error-v1` declares no thresholds and
the benchmark harness exits 2. No policy-quality, closed-loop or hardware claim
is made. No robot, camera, DDS domain, lease or motion path was used.

## 1. Scope

M2 is offline training and evaluation
([docs/m2/00-PLAN.md](../../docs/m2/00-PLAN.md),
[EVAL.md](../../docs/m2/EVAL.md) v1 frozen 2026-11-26). This record covers the
accepted own-real dataset, the formal 8000-micro-batch run, the seed-0
reproducibility rerun, the held-out teacher-forced evaluation and the formal
`jcheng-benchmark` replay.

It does not cover closed-loop control, task success, safety, hardware or
cross-cell transfer.

## 2. Gates

| Gate | Command | Level | Result | Evidence |
|---|---|---|---|---|
| Repository gate | `bash scripts/check_repo_gate.sh` | L0 | pass | [gate.txt](gate.txt) |
| Tests | `pytest -q tests` | L1 | pass (102 tests) | [pytest.txt](pytest.txt) |
| Dataset admission | `jcheng-dataset validate` | L1 | pass (0 errors / 0 warnings; 51 eps / 25,541 frames) | [quality report](../20261129_m2-formal-entry/own-real-piper_x-20261129-000004.quality.json) |
| Formal training | `jcheng-train formal --reuse-exports` | L1 | pass (8000 micro-batches / 1000 updates) | [train record](../20261130_m2-formal-train/train-record.json) |
| Reproducibility rerun | same config, seed and budget, new `--out` | L1 | pass (same record structure; checkpoint weights bit-identical) | [reproducibility.json](reproducibility.json) |
| Held-out evaluation | `jcheng-eval --samples 388 --seed 0` | L1 | pass (388 frames, 7 dims, no NaN/Inf) | [eval.json](../20261130_m2-formal-train/eval.json) |
| Benchmark replay | `jcheng-benchmark run --spec docs/m2/suites/m2-action-error-v1.yaml` | L4 | **inconclusive** (exit 2; no thresholds) | [benchmark report](../20261130_m2-formal-train/benchmark-report.json); [independent repeat](benchmark-run.txt) |
| No hardware path | `pytest -q tests/test_no_hardware.py` | L0 | pass | [pytest.txt](pytest.txt) |

## 3. Exit-condition check (00-PLAN §5)

| # | Condition | Result | Notes |
|---|---|---|---|
| 1 | Accepted dataset (`pass`) with `dataset_id`, root hash and source class | pass | quality `pass`, 0 errors / 0 warnings, `usable_for_training: true` |
| 2 | Reproducible training: fixed seed/batch/steps/dependencies; same record structure | pass | same structure and parameters; all ten checkpoint files identical except `train_config.json` (output path/time) |
| 3 | Hashed checkpoint and policy card; weights outside git | pass | `model.safetensors` `sha256:29de9ffe7a402e113b93d0ac3a0a1452f215b497c5c1067f4f9dfcf355b25ec4`; `/opt/jcheng/models/` |
| 4 | Pre-registered evaluation and formal benchmark acceptance | **inconclusive** | suite has no thresholds; benchmark exit 2 |
| 5 | own-real state `measured` with `truth_source=bus_read` | pass | per-episode `measurements.jsonl` (`GetBusServoState`) |
| 6 | No hardware motion path | pass | `tests/test_no_hardware.py`; no device, DDS or lease surface |

Overall: **inconclusive**. Condition 4 cannot be repaired after the fact: the
held-out episode was captured on 2026-11-29 and the metric was visible on
2026-11-30, so a threshold registered now would violate the pre-registration
rule in `EVAL.md` and the benchmark protocol. M2 is not closed by a policy
quality pass.

## 4. Training and reproducibility

Dataset pin: `own-real-piper_x-20261129-000004`,
`root_sha256 = sha256:262318c97331a89ed7161b5d3d438cb4cf4bf4e9c0c6398421739834baf36859`
(51 episodes / 25,541 frames, own-real, `truth_source=bus_read`). Split
`ep_0000`–`ep_0049` / `ep_0050` (25,153 / 388 frames), config
`sha256:526c8ff4c069ad0516545b3bab588d6b5fbe5754b98b894fee5c7cbb6ff68d69`.

| Item | First run (2026-11-30) | Rerun (2026-11-30) |
|---|---|---|
| Git commit / dirty | `5a17daf` / true (training-extra changes, committed afterwards) | `b1c2dbc` / true (another actor's uncommitted diagnostics edits in the shared checkout) |
| Started (UTC) | `2026-11-30T01:36:36Z` | `2026-11-30T03:48:08Z` |
| Duration | 6498.117 s | 6503.513 s |
| Micro-batches / optimizer updates | 8000 / 1000 | 8000 / 1000 |
| Batch × grad-accum (effective) | 8 × 8 (64) | 8 × 8 (64) |
| Seed | 0 | 0 |
| Peak memory | 3.80 GB | 3.80 GB |
| Final logged loss | 0.109 | 0.109 |
| `model.safetensors` | `sha256:29de9ffe…b25ec4` | `sha256:29de9ffe…b25ec4` (bit-identical) |

The rerun reused the validated exports (`exports.reused: true`) and reproduced
the same train-record structure, config block, dataset block, frozen split,
export hashes, training parameters and command (only `--output_dir` differs).
All ten checkpoint files are present in both runs; nine are bit-identical. The
only difference is `train_config.json`, which records the output directory and
timestamps. The model weights, preprocessor, postprocessor and tokenizer files
are identical, so the first-run evaluation applies to the same weights.

The rerun's `git_commit` is `b1c2dbc`, an evidence-only commit on top of the
training code at `d1540a9`; `git_dirty: true` is unrelated to the training code
paths and reflects another actor's uncommitted diagnostics work in the shared
checkout while the rerun completed.

Train records: [first](../20261130_m2-formal-train/train-record.json) and
[rerun](rerun-train-record.json); full rerun log [rerun-train.log](rerun-train.log).

## 5. Held-out evaluation

Teacher-forced over the whole held-out episode (`ep_0050`, 388 frames, 7
dimensions, chunk 50), seed 0, checkpoint `008000`:

| Metric | Value |
|---|---|
| `action_mae` | `0.1679957` rad |
| `action_rmse` (mean of per-frame RMSE) | `0.2557269` rad |
| `n_samples` | 388 |
| `chunk_size` | 50 |
| `action_dim` | 7 |
| `per_dim_mae` | `[0.0491648, 0.3376127, 0.2940566, 0.1808102, 0.0670686, 0.2297948, 0.0174624]` rad |

Report [eval.json](../20261130_m2-formal-train/eval.json); per-frame rows
[samples.jsonl](../20261130_m2-formal-train/samples.jsonl). Evaluation is
reported at L1 as a learning-side record. It is not a success rate and not an
acceptance.

The evaluation was not replayed during acceptance. The rerun checkpoint is
bit-identical to the evaluated checkpoint, so the recorded metrics apply to the
same weights; a separate inference-repeat claim is not made.

## 6. Benchmark replay

`jcheng-benchmark` 0.1.0 ran the frozen `m2-action-error-v1` suite (SHA-256
`2f9f1237d6de82a7c6104d058a68c77501090fe11a89b320afe96e8b83a5e2d2`) against
the 388-row JSONL (SHA-256
`0c5575131759ac6dfff61c4dd9accbaa9b5dd6a4ed59731e4a0d0c4b5d23d0f7`):

| Metric | mean | p50 | p95 | max |
|---|---|---|---|---|
| `action_mae_rad` | 0.167996 | 0.119919 | 0.556289 | 0.738270 |
| `action_rmse_rad` | 0.255727 | 0.191579 | 0.803510 | 0.989621 |

Result: **inconclusive**, exit code 2, reason `suite declares no thresholds; the
result is informational`. Report:
[benchmark-report.json](../20261130_m2-formal-train/benchmark-report.json) and
[benchmark-report.md](../20261130_m2-formal-train/benchmark-report.md). An
independent repeat of the same command during acceptance preparation produced
identical aggregates and exit code 2; its console record is
[benchmark-run.txt](benchmark-run.txt).

The p95 tail is much larger than the mean, so the mean must not be read as a
uniform fit. The suite is a learning-side proposal frozen on 2026-11-26; it has
not been promoted to the benchmark catalogue. A benchmark pass requires a new
suite version with thresholds registered before the next held-out capture.

## 7. Limitations

- One operator, one PiPER X cell and one temporal holdout episode; no
  cross-cell, cross-robot or generalization claim.
- Teacher-forced offline action error only; no closed-loop control, success
  rate, safety, torque or hardware behaviour claim.
- No threshold was registered before the data was captured, so the benchmark
  result is inconclusive and the policy quality is unverified.
- The rerun record's `git_dirty: true` reflects another actor's uncommitted
  work in the shared checkout, not a change to the training code; the rerun
  used the same training code as the first run (`b1c2dbc` is evidence-only on
  top of `d1540a9`).
- The evaluation was not replayed; the checkpoint is bit-identical, so the
  recorded metrics apply to the same weights.
- Datasets, exports and weights stay outside the repository; only summaries,
  hashes and recorded metric rows are checked in.

## 8. File index

| File | Content |
|---|---|
| `README.md` | This acceptance record |
| `gate.txt`, `pytest.txt` | Repository gate and test output in this worktree |
| `reproducibility.json` | Structured first-run/rerun comparison |
| `rerun-train-record.json` | Rerun train record |
| `rerun-train.log` | Full `lerobot-train` log of the rerun |
| `benchmark-run.txt` | Independent benchmark repeat console (exit 2) |
| `acceptance-report.json` | Machine-readable acceptance report (`acceptance-report.v1`) |
| `SHA256SUMS` | Hashes of the files above |
