# HXE-E04-20261203 — target visibility and reverse calibration

Offline, local-only follow-up to HXE-E03. No real-robot motion, no DDS hardware
path, no external upload.

## Result in one line

The reverse identity failure is **not** target occlusion (0826 Sprite is visible
in 40/40 episodes); it is a session/appearance shift. **1-shot calibration per
class closes it** (0.952; 5-shot 0.986), a target-visible 0818 bridge raises the
reverse zero-shot score from 0.698 to **0.945**, and a label-free **centre crop
70%** raises reverse to 0.827 and 1-shot to 0.984.

## Start here

- [HXE_E04_REPORT.md](HXE_E04_REPORT.md)
- [HXE_E04_PROTOCOL.json](HXE_E04_PROTOCOL.json)
- [NEXT_ACTIONS.md](NEXT_ACTIONS.md)
- [data/visibility.json](data/visibility.json)
- [data/reverse.json](data/reverse.json)
- [figures/e04_visibility.png](figures/e04_visibility.png)
- [figures/e04_reverse.png](figures/e04_reverse.png)
- [figures/e04_centroids.png](figures/e04_centroids.png)
- [figures/e04_crops.png](figures/e04_crops.png)

## Key numbers

Target visibility (colour audit, 50-90% wrist frames):

| session / class | flagged | note |
|---|---:|---|
| 0818 / Coca-Cola | 14/54 | ep2: target red 0.006, green 0.223; Sprite in front |
| 0818 / Sprite | 0/48 | clean |
| 0826 / Coke, Sprite | 0/41, 0/40 | clean; reverse failure is not occlusion |
| 0902 / Coca-Cola | 8/42 | mixed red/green views, target still present |
| 0902 / Sprite | 0/42 | clean |

Reverse 0902 -> 0826:

| train | test | macro-F1 |
|---|---|---:|
| 0902 all | 0826 all | 0.617 |
| 0902 balanced | 0826 all | 0.698 |
| 0902 balanced + 0818 visible | 0826 all | **0.945** |
| 0902 balanced + 1 0826 episode/class | 0826 E02 holdout | **0.952** |
| 0902 balanced + 5 0826 episodes/class | 0826 E02 holdout | **0.986** |

Centroid diagnosis: 0826 Sprite is slightly closer to 0902 BE WTR (cosine
0.870) than to 0902 Sprite (0.864), which is the geometric form of the reverse
confusion. Coke is better separated (0.880 vs 0.855).

Crops (label-free):

| input | reverse balanced | forward 0826->0902 | 1-shot 0826 holdout |
|---|---:|---:|---:|
| original full wrist | 0.698 | 0.852 | 0.952 |
| colour-blob crop | 0.671 | 0.767 | 0.854 |
| **centre crop 70%** | **0.827** | **0.869** | **0.984** |

COCO YOLOv8n/s bottle detection was unreliable on the probed wrist frames; the
colour-blob crop hurts because it selects coloured neighbours in BE WTR
episodes. The centre crop is the adopted simple baseline; a target-aware
detector/gripper-centred crop remains future work.

## Boundary

The colour audit is a proxy; BE WTR is not colour-audited. The 0818 bridge is a
specific earlier session, not a general solution (no BE WTR; 14/54 Coke views
unsafe). The few-shot calibration is same-session and offline. JCR-MMR-002 state is a
command cache; no task-success or real-robot claim. Raw data, image caches,
features and checkpoints stay outside the repository.
