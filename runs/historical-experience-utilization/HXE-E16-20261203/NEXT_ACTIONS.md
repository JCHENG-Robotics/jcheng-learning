# Next actions — HXE-E16-20261203

## P0

1. **Use Qwen as an abstention gate, not an accuracy booster.** Accepted
   accuracy 94%/83% at 83%/80% coverage; macro-F1 is flat on 0902.
2. **Do not claim Qwen verifies BE WTR**; BE WTR is still 0.80/0.55.

## P1

1. **BE WTR-specific fallback** when Qwen rejects both top candidates: run the
   `transparent glass bottle` prompt and re-judge; E09/E10 coverage was 85%.
2. **Operator review of `unknown` frames** rather than forcing a product label.
3. **Full-set evaluation** (all frames, not 20 episodes/class) before any
   deployment claim.

## P2

1. **DINOv3** when the gated request is approved.
2. **Third session** and **closed-loop action** remain as before.

## Do not

- Do not claim Qwen improves product accuracy; it mainly abstains.
- Do not hide the coverage drop (83%/80%) in reporting.
- Do not commit raw frames, crops, masks or weights.
