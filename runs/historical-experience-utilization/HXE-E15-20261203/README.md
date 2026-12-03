# HXE-E15-20261203 — SAM3 top-K + target selection

Offline only. No robot motion, no DDS, no device access.

## Result in one line

SAM3 top-5 bottle candidates + **centre-IoU selection** reaches **0.915 on
0826 / 0.837 on 0902**, beating top-1 (0.801/0.435) and slightly beating the
E14 centre50 baseline (0.884/0.824) on the same 60-frame subset. DINO-only
selection is worse; the centre/gripper prior is what picks the target.

## Start here

- [HXE_E15_REPORT.md](HXE_E15_REPORT.md)
- [data/topk_select.json](data/topk_select.json)
- [scripts/sam3_topk_server.py](scripts/sam3_topk_server.py)
- [scripts/hxe_e15_topk_select.py](scripts/hxe_e15_topk_select.py)

## Numbers

| session | top1 | centre_iou | dino | dino_centre | E14 centre50 |
|---|---:|---:|---:|---:|---:|
| 0826 | 0.801 | **0.915** | 0.915 | 0.915 | 0.884 |
| 0902 | 0.435 | **0.837** | 0.670 | 0.837 | 0.824 |

BE WTR remains weak (0.80/0.55); Coke/Sprite are strong (1.0/0.95+).

## Next

1. Qwen-verify the centre-IoU-selected crop, especially BE WTR.
2. Or use a product-specific BE WTR prompt (`transparent glass bottle`) as a
   fallback when DINO confidence is low.
3. DINOv3 when the HF gated request is approved.

## Boundary

60 frames/session (20 episodes/class, last frame), top-5 candidates, 2 operator
refs/class, no Qwen verification. Raw frames/crops stay outside the repo.
