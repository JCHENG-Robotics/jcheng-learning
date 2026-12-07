# HXE-E02-20261203 — active-wrist cross-session identity

Offline, local-only follow-up to HXE-E01. No real-robot motion, no DDS hardware
path, no external upload.

## Result in one line

With the active right-wrist near-grasp view, product identity transfers from
0826 to 0902 at **0.847 macro-F1** (frozen ResNet18 + linear) and **0.889**
(cosine prototype); the full front frame stays at the balanced majority
baseline (0.167). Five calibration episodes per class reach **0.965**.

## Start here

- [VISUAL_TRANSFER_REPORT.md](VISUAL_TRANSFER_REPORT.md)
- [HXE_E02_PROTOCOL.json](HXE_E02_PROTOCOL.json)
- [NEXT_ACTIONS.md](NEXT_ACTIONS.md)
- [data/results.json](data/results.json)
- [figures/e02_cross_session.png](figures/e02_cross_session.png)
- [figures/e02_few_shot.png](figures/e02_few_shot.png)
- [figures/e02_confusion.png](figures/e02_confusion.png)

## What changed from E01

| item | E01 | E02 |
|---|---|---|
| identity input | full front frame, 64x64 | active wrist_right, near-grasp, 224x224 |
| active camera | wrist_left | wrist_right (every JCR-MMR-002 episode actuates the right gripper) |
| cross-session classes | 0902 episodes 0-19 (50% Coke) | 0902 balanced 42/42/42, 21/21 held out |
| representation | small CNN from scratch | frozen ImageNet ResNet18 + linear/prototype; scratch CNN baseline |
| cross-session identity | 0.133 = training majority | 0.847 linear / 0.889 prototype |

## Boundary

JCR-MMR-002 state is a command cache and task labels are episode-level strings, not
measured success. E02 is an identity result only; it makes no action-control,
task-success, cross-device or production claim. Raw data, image caches,
features and checkpoints stay outside the repository.
