# M3 runtime adapter smoke — formal checkpoint (2026-11-30)

Status: **L1 offline adapter smoke.** One recorded held-out frame; this is not
an evaluation, not acceptance and no hardware path. It validates that the
Jazzy node's `SmolVLAAdapter` loads the formal checkpoint with the training
pre/post processors and produces a finite 50x7 chunk from a recorded
observation (state + both camera views).

## Scope

- Checkpoint `/opt/jcheng/models/m2-formal-piper-x-v1-20261130/checkpoints/008000/pretrained_model`,
  `model.safetensors` `sha256:29de9ffe…b25ec4`.
- Held-out export `~datasets/jcheng-work/m2-formal-20261130/lerobot-val`,
  `meta/info.json` `sha256:7756072a…a6276`.
- Frame 0 of `ep_0050`, task `商品整理`, seed 0, CUDA; `torch 2.15.0`,
  `lerobot 0.7.0`, `numpy 2.2.6`, Python 3.12.3.
- The adapter is the runtime one in
  `ros2_ws/src/jcheng_learning_inference/jcheng_learning_inference/adapter.py`;
  the script constructs the same `Observation` the node would build.

## Result

| quantity | value |
|---|---:|
| prediction shape | `(50, 7)` |
| finite | true |
| `action_mae_rad` | 0.0628 |
| `action_rmse_rad` | 0.1092 |
| `first_step_mae_rad` | 0.0305 |
| CUDA peak | 926.7 MiB |

The full 388-frame teacher-forced record is `action_mae 0.1680 rad`
(`evidence/20261130_m2-formal-train/`). This single-frame smoke is **not** a
comparable evaluation: the frame is easier than the episode mean and the
flow-matching noise differs. Do not present 0.0628 as an improvement.

A gross preprocessing mismatch (channel order, range or camera mapping) would
show as a large error here; the 0.06 rad result indicates the adapter matches
the training preprocessing path.

## Limitations

- One frame, one seed, one checkpoint; not a distribution or a success rate.
- No robot, camera device, DDS, lease, intent or motion path was used.
- The model output is a proposal; the system layer still owns motion authority.

## Files

| file | content |
|---|---|
| `smoke.json` | machine-readable result (schema `jcheng.m3.adapter-smoke.v1`) |
| `smoke.log` | complete command output |
| `SHA256SUMS` | SHA-256 of the files above |

Reproduce with the training venv:

```bash
HF_HUB_OFFLINE=1 python scripts/smoke_skill_adapter.py \
  --checkpoint /opt/jcheng/models/m2-formal-piper-x-v1-20261130/checkpoints/008000/pretrained_model \
  --dataset ~/datasets/jcheng-work/m2-formal-20261130/lerobot-val \
  --out evidence/20261130_m3-adapter-smoke/smoke.json
```
