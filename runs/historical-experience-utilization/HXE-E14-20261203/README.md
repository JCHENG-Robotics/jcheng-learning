# HXE-E14-20261203 — SAM3 bottle crop vs centre50

Offline only. No robot motion, no DDS, no device access.

## Result in one line

A class-agnostic SAM3 `bottle` top-1 crop is **worse than centre50**: 0826
0.770 vs 0.884, 0902 0.435 vs 0.824 (prototype macro-F1). `bottle` finds *a*
bottle, not the grasped target; BE WTR recall collapses to 0.05 on 0902.

## Start here

- [HXE_E14_REPORT.md](HXE_E14_REPORT.md)
- [data/bottle_match.json](data/bottle_match.json)
- [scripts/hxe_e14_bottle_match.py](scripts/hxe_e14_bottle_match.py)

## Numbers

| session | SAM3 bottle | centre50 |
|---|---:|---:|
| 0826 | 0.770 | **0.884** |
| 0902 | 0.435 | **0.824** |

The reference gallery is fine: all six operator images crop at SAM3 score
0.97-0.98. The failure is target selection in the cluttered scene.

## Next

1. SAM3 top-K candidates + select by image-centre/gripper proximity, not top-1.
2. Or use product-specific prompts (Coke/Sprite/transparent glass) as in E09/E10.
3. Qwen-verify the selected crop.
4. If none beats centre50 on the same subset, keep centre50.

## Boundary

60 frames/session (20 episodes/class, last frame), top-1 SAM3, no Qwen
verification. DINOv3 still gated. Raw frames/overlays stay outside the repo.
