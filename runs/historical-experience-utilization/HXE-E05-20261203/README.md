# HXE-E05-20261203 — label-free crop grid

Offline, local-only follow-up to HXE-E04. No real-robot motion, no DDS hardware
path, no external upload.

## Result in one line

A tighter **centre 50% crop** beats the E04 centre 70%: reverse 0902 -> 0826
goes **0.837 -> 0.984**, forward 0826 -> 0902 **0.868 -> 0.890**, 1-shot
**0.972 -> 0.997**, 5-shot **0.998 -> 1.000**. The win is label-centric: the
crop keeps the printed product label/logo centred.

## Start here

- [HXE_E05_REPORT.md](HXE_E05_REPORT.md)
- [HXE_E05_PROTOCOL.json](HXE_E05_PROTOCOL.json)
- [NEXT_ACTIONS.md](NEXT_ACTIONS.md)
- [data/crop_grid.json](data/crop_grid.json)
- [figures/e05_crop_grid.png](figures/e05_crop_grid.png)

## Crop grid

| crop | reverse balanced | forward 0826->0902 | 1-shot | 5-shot |
|---|---:|---:|---:|---:|
| full | 0.698 | 0.852 | 0.952 | 0.986 |
| centre 70% | 0.837 | 0.868 | 0.972 | 0.998 |
| **centre 50%** | **0.984** | **0.890** | **0.997** | **1.000** |
| bottom 70% | 0.591 | 0.867 | 0.975 | 0.998 |
| bottom 55% | 0.674 | 0.841 | 0.948 | 0.992 |
| top 70% | 0.665 | 0.859 | 0.915 | 0.983 |

The 0818 target-visible bridge with centre50 is 0.955 (BE WTR 0.88, Coke 1.0,
Sprite 1.0).

## Boundary

All crops are fixed geometric heuristics, not detectors. centre50 is
label-centric: it likely relies on the printed label/logo being centred, and it
can miss an off-centre or occluded target (0818 ep2 still fails the visibility
gate). The few-shot calibration is same-session. JCR-MMR-002 state is a command cache;
no task-success, real-robot or production claim. Raw data, image caches,
features and checkpoints stay outside the repository.
