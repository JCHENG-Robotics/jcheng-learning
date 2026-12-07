# HXE-E13 — DINOv2 reference-image product matching (mock gallery)

> Offline only. No robot motion, no DDS, no device access. DINOv2 ViT-S/14
> weights are in the local torch cache, not the repository.

## 1. The proposed pipeline

1. **Bottle proposal**: SAM3 `bottle` prompt (or a class-agnostic detector)
   returns one or more bottle masks/boxes.
2. **Crop** each candidate bottle.
3. **DINOv2 embedding** of each crop.
4. **Reference matching**: cosine similarity to the operator's product images
   (one folder per SKU).
5. **Verify**: threshold + optional Qwen judge; low similarity -> unknown.

This replaces "train a 3-class detector on noisy pseudo-boxes" with
"detect a bottle, then compare it to the real product references".

## 2. Mock-gallery test (done)

Because the operator's reference images are not sent yet, the gallery was built
from JCR-MMR-002 itself: 5 centre50 crops per class from one session; test on the other
session. DINOv2 ViT-S/14, cosine similarity.

| direction | max-similarity macro-F1 | prototype macro-F1 |
|---|---:|---:|
| 0826 gallery -> 0902 test | 0.834 | **0.849** |
| 0902 gallery -> 0826 test | **0.978** | 0.978 |

Per-class (max / prototype):

| direction | BE WTR | Coca-Cola | Sprite |
|---|---:|---:|---:|
| 0826 -> 0902 | 0.857 / 0.720 | 0.970 / 0.982 | 0.673 / 0.848 |
| 0902 -> 0826 | 0.998 / 1.000 | 0.942 / 0.939 | 0.994 / 0.994 |

Reference: E05 centre50 classifier is 0.890 forward / 0.984 reverse. DINO with
only 5 reference images per class is close on the reverse direction and lower on
the forward Sprite class. The operator's clean product images should help.


## 2b. Operator reference gallery (DINOv2 ViT-S, 2 images/class)

The six operator images (Coca-Cola / Sprite / BE WTR front+back) were used as
the gallery, with a centre-80% crop; test on the JCR-MMR-002 sessions.

| direction | max macro-F1 | prototype macro-F1 |
|---|---:|---:|
| operator -> 0902 | 0.847 | **0.875** |
| operator -> 0826 | 0.906 | **0.952** |

Per-class (prototype): 0902 BE WTR 0.744 / Coke 0.997 / Sprite 0.887; 0826
BE WTR 0.955 / Coke 0.963 / Sprite 0.938. Only two references per class and a
different domain (hand-held vs wrist camera) already approach centre50
(0.890 / 0.984).

DINOv3 weights are gated (HF 401; Meta application). The selected public upgrade
is SigLIP 2 base; its 1.5 GB weight download is in progress, then the same
operator gallery will be re-run with `--model siglip2`.


## 2c. SigLIP 2 base (operator gallery)

`google/siglip2-base-patch16-224`, SiglipVisionModel pooler features, operator
gallery (2 images/class, centre-80% crop):

| direction | max macro-F1 | prototype macro-F1 |
|---|---:|---:|
| operator -> 0902 | 0.779 | 0.778 |
| operator -> 0826 | 0.899 | 0.869 |

Per-class: Coca-Cola 1.000 both directions; Sprite 0.833/0.860 (0902) and
0.988/0.994 (0826); **BE WTR 0.521/0.500 (0902) and 0.740/0.657 (0826)**.

SigLIP 2 is worse than DINOv2 ViT-S for this task, specifically on the clear
BE WTR bottle: its semantic features are strong for Coke/Sprite but weak for the
transparent object. It is not the right backbone for the transparent-bottle
reference match. DINOv2 ViT-S remains the current best (0.875/0.952); DINOv2
ViT-B/14 is downloading as the next comparison. DINOv3 is gated.


## 2d. Backbone comparison (operator gallery)

| backbone | operator -> 0902 (prototype) | operator -> 0826 (prototype) |
|---|---:|---:|
| **DINOv2 ViT-S/14** | **0.875** | **0.952** |
| DINOv2 ViT-B/14 | 0.830 | 0.915 |
| SigLIP 2 base | 0.778 | 0.869 |

DINOv2 ViT-S is the empirical best for this transparent-bottle reference match.
ViT-B is not consistently better; SigLIP 2 is strong on Coca-Cola (1.0) but weak
on BE WTR (0.50-0.74). DINOv3 is gated and was not tested. The next improvement
should come from better bottle crops (SAM3 on the reference and scene), not a
larger generic backbone.

## 3. What is implemented / not yet

Implemented:

- `scripts/hxe_e13_dino_gallery.py` — DINOv2 ViT-S/14, centre50 crops, gallery
  from JCR-MMR-002, max-similarity and prototype matching.

Not yet:

- SAM3 `bottle` candidate extraction and top-K crops (the current advisor
  returns the top-1 mask).
- Loading the operator's reference directory instead of the JCR-MMR-002 mock gallery.
- Qwen verification of the matched crop.

## 4. What the operator should send

Put 1-10 images per product under:

```
<data-root>/hxe-e13-20261203/references/
  BE_WTR/       clear BE WTR bottle
  Coca-Cola/    Coca-Cola bottle
  Sprite/       Sprite bottle
```

Plain or cluttered background is fine; the product must be visible. A zip is
also fine. No images are committed to git.

## 5. Verdict

The DINOv2 reference-matching direction is **viable**: 0.85-0.98 with five mock
references, comparable to centre50 on the reverse direction and only weaker on
forward Sprite. The next step is to substitute the operator's product images and
add the SAM3 bottle candidates; this is the right place to spend the next round,
not more pseudo-box detector training.

## 6. Limits

- Mock gallery uses JCR-MMR-002 centre50 crops, not detected bottles.
- 5 references/class; no operator product images yet.
- DINOv2 ViT-S/14 only; ViT-B/14 may improve fine-grained Sprite, at more VRAM.
- No Qwen verification yet; no real robot or closed-loop claim.
