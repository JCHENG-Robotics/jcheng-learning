# HXE-E13-20261203 — DINOv2 reference matching (mock gallery)

Offline only. No robot motion, no DDS, no device access.

## Result in one line

DINOv2 ViT-S with **2 operator reference images per class** reaches **0.875**
(prototype) on 0902 and **0.952** on 0826. SigLIP 2 base was tested and is
worse (**0.778 / 0.869**, BE WTR recall 0.50-0.74); DINOv2 ViT-S remains best,
DINOv2 ViT-B/14 is the next comparison, DINOv3 is gated.

## Start here

- [HXE_E13_REPORT.md](HXE_E13_REPORT.md)
- [data/dino_gallery.json](data/dino_gallery.json)
- [scripts/hxe_e13_dino_gallery.py](scripts/hxe_e13_dino_gallery.py)

## Next

Send 1-10 product images per SKU under:

```
<data-root>/hxe-e13-20261203/references/
  BE_WTR/
  Coca-Cola/
  Sprite/
```

Then we:
1. load the operator gallery instead of the K27 mock gallery;
2. add SAM3 `bottle` candidates (top-K masks);
3. embed each bottle crop, match to the references, optionally Qwen-verify;
4. report product ID + bbox + similarity, or `unknown`.

## Boundary

The current result is a mock-gallery test on K27 centre50 crops, not detected
bottles. No operator images yet; no Qwen verification; no robot or production
claim. DINOv2 weights stay in the local torch cache, not the repository.
