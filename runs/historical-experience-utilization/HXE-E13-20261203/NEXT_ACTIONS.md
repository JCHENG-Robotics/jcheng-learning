# Next actions — HXE-E13-20261203

## P0

1. **Collect operator product references.** 1-10 images per SKU under
   `references/BE_WTR`, `references/Coca-Cola`, `references/Sprite`. This is the
   missing input for the real test.
2. **Add `--ref-dir` to the matcher.** Load the operator gallery, use full
   images (not centre50), and keep the JCR-MMR-002 centre50 path as the mock test.

## P1

1. **Add SAM3 bottle candidates.** Use the `bottle` prompt and return top-K
   masks/boxes; crop each, DINO-match, select the best reference match.
2. **Qwen verification.** Ask Qwen to confirm a low-margin or ambiguous match
   ("is this the BE WTR bottle?") and emit `unknown` below a threshold.
3. **Evaluate on JCR-MMR-002 0826/0902** with the operator gallery; compare with the
   centre50 reference (0.890 / 0.984).

## P2

1. **ViT-B/14** if Sprite remains weak; check 6 GB VRAM.
2. **Third session** and **closed-loop action** remain as before.

## Do not

- Do not claim the mock-gallery result is a real product-ID result.
- Do not commit reference images or DINOv2 weights.
- Do not resume pseudo-box detector training; E11 showed it is not viable.
