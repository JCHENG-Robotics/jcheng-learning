# Next actions — HXE-E17-20261203

## P0

1. **Stop prompt/threshold tuning for BE WTR.** Fallback adds 0.004 macro-F1 on
   0902, nothing on 0826, and introduces a Sprite->BE WTR false accept.
2. **Use `unknown` + operator review** for the remaining BE WTR frames; do not
   force a label.

## P1

1. **Third 3-class session or manual BE WTR labels** if BE WTR must be solved;
   the failure is transparent-bottle detection/representation, not wording.
2. **DINOv3** only if the gated request is approved; it may improve features but
   does not fix a missing bottle crop.

## P2

1. **Full-set evaluation** (all frames) of the top-K + centre-IoU + Qwen gate
   before any deployment claim.
2. **Closed-loop action** remains separate and unauthorized.

## Do not

- Do not claim BE WTR is solved; it is 0.80/0.55.
- Do not add more prompt variants without a new failure analysis.
- Do not commit raw frames, crops, masks or weights.
