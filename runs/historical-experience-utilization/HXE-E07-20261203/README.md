# HXE-E07-20261203 — task-specific 3-class detector

Offline, local-only. No real robot, no DDS path, no external upload. The detector
is trained on pseudo-labels, not human boxes.

## Result in one line

A YOLOv8n 3-class detector fits the pseudo-labels well (mAP50 0.985 forward,
0.984 reverse) but **fails the clear BE WTR bottle across sessions** (episode
recall 0.00 forward, 0.16 reverse). Overall detector identity is 0.522/0.653
macro-F1 vs **0.890/0.984 for the centre50 classifier**. The pseudo-label
detector is not a replacement.

## Start here

- [HXE_E07_REPORT.md](HXE_E07_REPORT.md)
- [data/detector_eval.json](data/detector_eval.json)
- [data/detector_training.json](data/detector_training.json)
- [figures/e07_detector.png](figures/e07_detector.png)
- [figures/e07_detector_overall.png](figures/e07_detector_overall.png)

## Key table

| direction | detector episode macro-F1 | BE WTR | Coca-Cola | Sprite | centre50 reference |
|---|---:|---:|---:|---:|---:|
| forward 0826 -> 0902 | 0.522 | 0.00 | 0.95 | 1.00 | 0.890 |
| reverse 0902 -> 0826 | 0.653 | 0.16 | 1.00 | 1.00 | 0.984 |

The detector learns the coloured bottles (Coca-Cola/Sprite) but not clear water.
The BE WTR pseudo-label is only a central box; the class score collapses to
Coke/Sprite at the cross-session test.

## Boundary

Pseudo-labels, not human boxes; mAP is against pseudo-labels. The detector is
not calibrated; episode aggregation is a simple confidence sum. Only 0826 <-> 0902;
no third session. No real robot or closed-loop success. Raw datasets, weights,
detections and caches stay outside the repository.
