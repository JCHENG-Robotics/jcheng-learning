# Next actions — HXE-E14-20261203

## P0

1. **Keep centre50 as the target prior.** Naive SAM3 `bottle` top-1 is worse
   (0.770/0.435 vs 0.884/0.824); it selects a salient bottle, not the grasped
   target.
2. **Do not build the product-ID pipeline on `bottle` top-1.**

## P1

1. **SAM3 top-K candidates + target selection.** Select the candidate nearest
   the image centre/gripper, or the one with the best DINO match *and* a centre
   prior. Measure on the same 60-frame subset.
2. **Alternatively, product-specific prompts** (Coke/Sprite/transparent glass)
   as in E09/E10; BE WTR coverage was 85% there.
3. **Qwen-verify the selected crop** after selection.

## P2

1. **DINOv3** when the HF gated request is approved; current request is still
   `awaiting review`.
2. **Third session / closed-loop action** remain as before.

## Do not

- Do not claim SAM3 bottle detection improves identity; it does not.
- Do not use reference SAM3 crops as the problem; they are fine (0.97-0.98).
- Do not commit raw frames, crops, masks or weights.
