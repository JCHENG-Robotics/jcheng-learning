# HXE-E15 — SAM3 top-K + target selection

> Offline only. No robot motion, no DDS, no device access. The Orin top-K
> service was stopped after the batch.

## 1. Question

E14 showed that SAM3 `bottle` top-1 selects a salient bottle, not the grasped
target. E15 asks whether top-K candidates plus a target-selection rule fix it.

## 2. Setup

- SAM3 `bottle` prompt, **top-5 masks** per frame (new top-K service, no Qwen).
- Operator reference images (6, max side 1280) cropped with SAM3; DINOv2
  ViT-S/14 gallery.
- Test: 20 episodes/class per session, last frame (60 frames/session).
- For each frame, crop all 5 candidates, compute DINO class scores and the
  IoU with the centre50 box `(56,56,168,168)`.
- Selection strategies:
  - `top1`: highest SAM3 score.
  - `centre_iou`: highest IoU with centre50.
  - `dino`: highest DINO confidence.
  - `dino_centre`: 0.7 * DINO confidence + 0.3 * centre-IoU.
  - `dino_gate`: among candidates with IoU >= 0.1, highest DINO confidence.

## 3. Results

| session | top1 | centre_iou | dino | dino_centre | dino_gate | E14 centre50 |
|---|---:|---:|---:|---:|---:|---:|
| 0826 | 0.801 | **0.915** | 0.915 | 0.915 | 0.915 | 0.884 |
| 0902 | 0.435 | **0.837** | 0.670 | 0.837 | 0.815 | 0.824 |

Per-class (centre_iou):
- 0826: BE WTR 0.80 / Coke 1.00 / Sprite 0.95.
- 0902: BE WTR 0.55 / Coke 1.00 / Sprite 1.00.

The E14 centre50 column is the same 60-frame subset with the E14 reference
gallery; it is the external comparison, not the E15 internal centre50 row
(which uses SAM3-cropped references and is lower: 0.681/0.790).

## 4. Verdict

**Top-K + centre-IoU selection is the right target-selection recipe.** It beats
top-1 by +0.115 (0826) and +0.402 (0902), and slightly beats E14 centre50
(+0.031 / +0.013) on the same subset. DINO-only selection is worse: it picks the
most confidently matched bottle, which is often the wrong one. The centre prior
is what selects the grasped target.

BE WTR is still the weak class (0.80/0.55); the next step is a Qwen verification
or a product-specific BE WTR prompt, not more candidates.

## 5. Limits

- 20 episodes/class, last frame only.
- Top-5 candidates; no temporal tracking.
- Operator gallery has 2 images/class.
- No Qwen verification in this pass.
- DINOv2 ViT-S; DINOv3 still gated/pending.
