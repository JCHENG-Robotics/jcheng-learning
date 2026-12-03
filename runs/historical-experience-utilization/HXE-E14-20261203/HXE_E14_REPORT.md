# HXE-E14 — SAM3 bottle crop vs centre50

> Offline only. No robot motion, no DDS, no device access. The Orin advisor was
> stopped after the batch.

## 1. Question

The operator suggested: detect the bottle first, then compare crops to product
reference images with DINOv2. E14 tests the first step: does a class-agnostic
SAM3 `bottle` crop beat the gripper-aligned centre50 crop?

## 2. Setup

- SAM3 `bottle` prompt, top-1 mask, gate 2.0 (no Qwen; only mask/bbox needed).
- Operator reference images (6, resized to max side 1280) are cropped with SAM3;
  all six produced a mask (score 0.97-0.98).
- Test: 20 episodes/class per session, last frame (60 frames/session); same set
  for the centre50 control.
- DINOv2 ViT-S/14 embeddings; max-similarity and prototype matching.

## 3. Results

| session | crop | max macro-F1 | prototype macro-F1 | BE WTR recall (proto) |
|---|---|---:|---:|---:|
| 0826 | SAM3 bottle | 0.801 | 0.770 | 0.50 |
| 0826 | centre50 | **0.882** | **0.884** | 0.95 |
| 0902 | SAM3 bottle | 0.435 | 0.435 | **0.05** |
| 0902 | centre50 | **0.747** | **0.824** | 0.55 |

Per-class (prototype):
- 0826 bottle: BE WTR 0.50 / Coke 1.00 / Sprite 0.85; centre: 0.95 / 0.80 / 0.90.
- 0902 bottle: BE WTR 0.05 / Coke 0.65 / Sprite 0.85; centre: 0.55 / 1.00 / 0.95.

## 4. Verdict

**Naive SAM3 `bottle` top-1 is worse than centre50.** `bottle` finds *a* bottle,
not the grasped/target bottle; in the cluttered wrist view it often selects a
Sprite/Coke, which is why BE WTR collapses on 0902. The wrist camera's centre50
is already a strong gripper-aligned target prior.

The reference-image side is fine (SAM3 crops the operator bottles at 0.97-0.98);
the failure is **target selection in the scene**, not the reference gallery.

## 5. What would make bottle detection useful

1. **Top-K candidates** from SAM3 and select the candidate nearest the image
   centre/gripper, or the one whose DINO match is most confident *and* close to
   the gripper.
2. **Product-specific prompts** (`Coca-Cola bottle`, `Sprite bottle`,
   `transparent glass bottle`) instead of generic `bottle`; this is what E09/E10
   used for BE WTR, with 85% coverage.
3. **Qwen verification** of the selected crop (not just category-level).
4. If none of these beats centre50 on the same 60-frame subset, keep centre50.

## 6. Limits

- 60 frames/session (20 episodes/class), last frame only.
- Top-1 SAM3 mask only; no multi-candidate selection.
- No Qwen verification in this pass.
- DINOv2 ViT-S; DINOv3 is gated/pending.
