# M2 diagnostics — shadow rollout and overfitting control (2026-11-30)

Status: **L1 offline GPU diagnostic. Not `docs/m2/EVAL.md` v1, not acceptance,
no success rate and no hardware claim.** Both runs use the formal `008000`
checkpoint (`model.safetensors` `sha256:29de9ffe…b25ec4`) and the pinned
`own-real-piper_x-20261129-000004` exports from the formal run.

## 1. Scope

- **A — shadow rollout** on the held-out episode `ep_0050` (388 frames): the
  predicted first action is fed back as the next state (`feedback`), and
  chunks are executed open loop with a re-anchor every 50 steps (`chunked`).
  Camera frames are recorded; there is no plant, contact model or robot.
- **C — overfitting control**: teacher-forced action error on 388 training
  frames sampled uniformly across the 50 training episodes, compared with the
  held-out 388 frames under the same seed.

The protocol, metrics and allowed wording are in
[docs/m2/DIAGNOSTICS.md](../../docs/m2/DIAGNOSTICS.md). Nothing here changes
the frozen EVAL.md v1 definitions.

## 2. Environment and commands

- Host: RTX 3060 Laptop 6 GB; venv `~/.cache/jcheng-learning/venv`;
  `lerobot 0.7.0`, `torch 2.15.0`, Python 3.12.3; `HF_HUB_OFFLINE=1`.
- GPU before/after: 192 MiB used (desktop session). The running eval process
  was observed at 1.1 GB, well inside the 6 GB card.
- Durations: holdout 114 s, train control 116 s, rollout 117 s
  (`runs.txt`).

```bash
CKPT=/opt/jcheng/models/m2-formal-piper-x-v1-20261130/checkpoints/008000/pretrained_model
TRAIN=~/datasets/jcheng-work/m2-formal-20261130/lerobot-train
VAL=~/datasets/jcheng-work/m2-formal-20261130/lerobot-val

jcheng-eval teacher --checkpoint "$CKPT" --dataset "$VAL" \
  --samples 388 --split held_out --sample-mode sequential --seed 0 \
  --out holdout-eval.json --jsonl holdout-samples.jsonl

jcheng-eval teacher --checkpoint "$CKPT" --dataset "$TRAIN" \
  --samples 388 --split train --sample-mode uniform --seed 0 \
  --out overfit-train-eval.json --jsonl overfit-train-samples.jsonl

jcheng-eval rollout --checkpoint "$CKPT" --dataset "$VAL" \
  --modes both --split held_out --seed 0 \
  --out rollout.json --jsonl rollout-samples.jsonl
```

## 3. Results

### 3.1 C — train vs held-out teacher-forced (same 388 frames each)

The held-out rerun reproduces the formal record exactly:
`action_mae 0.16799572778960678`, `action_rmse 0.2557268961687985`, and the
same seven per-dimension values.

| metric | train (uniform 388) | held-out (388) | train / held-out |
|---|---:|---:|---:|
| `action_mae` (EVAL v1, padded steps included) | 0.1305 | 0.1680 | 0.777 |
| `action_mae_valid` (padding-masked) | 0.1333 | 0.1755 | **0.760** |
| `action_rmse` | 0.1954 | 0.2557 | 0.764 |
| `action_rmse_valid` | 0.1937 | 0.2539 | 0.763 |
| valid / padded steps | 18,595 / 805 | 18,175 / 1,225 | — |

Per-dimension MAE on valid steps (rad; d6 is the gripper, metres):

| dim | train | held-out | ratio |
|---|---:|---:|---:|
| d0 | 0.0694 | 0.0485 | 1.431 |
| d1 | 0.2342 | 0.3345 | 0.700 |
| d2 | 0.1972 | 0.2935 | 0.672 |
| d3 | 0.1570 | 0.1784 | 0.880 |
| d4 | 0.0798 | 0.0656 | 1.217 |
| d5 | 0.1533 | 0.2286 | 0.671 |
| d6 (gripper, m) | 0.0143 | 0.0174 | 0.818 |

### 3.2 A — `feedback` shadow rollout (388 steps, no NaN/Inf)

The state is the previous predicted action; camera frames stay recorded.

| quantity | value |
|---|---:|
| mean `action_mae` | **0.4619 rad** |
| median / p95 / max | 0.4222 / 0.8170 / 0.9131 rad |
| first step (t=0, recorded state) | 0.0333 rad |
| first 10 steps mean | 0.0789 rad |
| last 10 steps mean | 0.2718 rad |
| last-10 / first-10 | **3.44×** |
| mean state error | 0.4587 rad |
| finite steps / stopped early | 388 / no |

Window means (39 frames each, last 37):

| frames | MAE | state error |
|---|---:|---:|
| 0–38 | 0.1847 | 0.1789 |
| 39–77 | 0.4981 | 0.4068 |
| 78–116 | 0.8250 | 0.8233 |
| 117–155 | 0.7635 | 0.7681 |
| 156–194 | 0.6045 | 0.6416 |
| 195–233 | 0.4100 | 0.4186 |
| 234–272 | 0.4467 | 0.4464 |
| 273–311 | 0.4315 | 0.4497 |
| 312–350 | 0.2042 | 0.2053 |
| 351–387 | 0.2396 | 0.2367 |

The error is not monotonic: it peaks in frames 78–155 and falls towards the
end of the episode. The state-error curve tracks the action-error curve almost
exactly, which is expected because the fed-back state is the previous
prediction.

### 3.3 A — `chunked` shadow rollout (re-anchor every 50 steps)

Eight chunks; 388 valid steps; overall MAE **0.1788 rad**, RMSE 0.2431 rad.

| step in chunk | MAE | chunks contributing |
|---:|---:|---:|
| 0 | 0.0652 | 8 |
| 4 | 0.0940 | 8 |
| 9 | 0.1262 | 8 |
| 19 | 0.1803 | 8 |
| 29 | 0.2026 | 8 |
| 39 | 0.2225 | 7 |
| 49 | **0.2525** | 7 |

Within one 50-step chunk the error grows **3.9×** (0.065 → 0.253 rad), i.e. a
50-step (1.67 s) open-loop chunk is materially worse at its end than at its
start.

## 4. Reading

- **The 0.168 rad teacher-forced number does not carry into self-conditioned
  control.** With the predicted action fed back, mean error is 0.462 rad
  (2.6× the padding-masked held-out teacher-forced mean) and the last 10 steps
  are 3.4× the first 10. Frequent re-planning limits the damage: the chunked
  run, which re-anchors to the recorded state every 50 steps, averages
  0.179 rad.
- **The feedback curve is not a divergence test that failed.** All 388 steps
  stayed finite; the error rose mid-episode and fell again. Part of that shape
  is the shadow setup (recorded frames keep showing the real scene, which pulls
  predictions back) and part may be the policy; do not read the decline as
  recovery capability.
- **C shows mild overfitting, not memorisation.** Training error is 24% lower
  than held-out on the same 388-frame budget, and the gap is not uniform: d0
  and d4 are actually worse on the training frames. The held-out number is
  therefore not an outlier, but the checkpoint has clearly seen the training
  episodes.
- **Deployment implication.** Both diagnostics say this checkpoint is suitable
  for offline analysis and as an M3 fixture, not for closed-loop motion. The
  next decisive steps are more data/another training budget (with a new
  held-out episode), the M3 contract-first wrapper, and a simulator plant; a
  real-robot rollout still needs separate per-session authorization.

## 5. Limitations

- Shadow rollout only: recorded vision, no plant, no contact, no closed loop
  with the robot.
- The fed-back state assumes the arm reaches the commanded position exactly;
  real tracking error is absent.
- The state error includes one control step of natural motion.
- Flow-matching sampling is stochastic; one seed (0), one checkpoint, one
  operator, one held-out episode.
- Joint and gripper units are mixed in the aggregates; per-dimension values are
  the meaningful comparison.
- These are diagnostics, not `jcheng-benchmark` acceptance; no thresholds are
  registered and no hardware path was used.

## 6. Files

| file | content |
|---|---|
| `holdout-eval.json`, `holdout-samples.jsonl` | held-out teacher-forced rerun with the padding-aware fields |
| `overfit-train-eval.json`, `overfit-train-samples.jsonl` | training-split overfitting control |
| `rollout.json`, `rollout-samples.jsonl` | shadow rollout (feedback + chunked) |
| `*.log` | complete command output for each run |
| `runs.txt`, `gpu-before.txt`, `gpu-after.txt` | timings and GPU state |
| `pytest.txt`, `gate.txt` | test-extra suite (98 passed, 4 skipped: `av`/`lerobot` extras absent) and repository gate |
| `pytest-full.txt` | full suite in the training venv (102 passed) |
| `SHA256SUMS` | SHA-256 of every file above |

No dataset, image or model weight is checked in; the checkpoint stays in
`/opt/jcheng/models/`.
