# Next actions — HXE-E09-20261203

## P0

1. **Lower the SAM3 gate to 0.7 and add a `clear glass bottle` fallback.** Many
   correct BE WTR targets are SKIP at 0.70-0.79; re-judge them with Qwen rather
   than dropping them.
2. **Estimate precision, not just coverage.** Expand accepted episodes to all 8
   frames and manually audit 20-30 masks; report precision and false-accept
   cases before using them as labels.

## P1

1. **Use accepted BE WTR masks/boxes as labels for E07 retraining.** Only after
   precision >=80%; the E07 BE WTR episode recall is 0.00 forward / 0.16
   reverse, so this is the direct gap.
2. **Hybrid fallback.** Detector for Coca-Cola/Sprite + centre50 for BE WTR,
   calibrated confidence gate; compare with centre50 alone.
3. **Manual/semi-manual BE WTR boxes** remain the safe fallback.

## P2

1. **Third session** (E06 protocol) to test whether BE WTR is a class or a
   session problem.
2. **Action closed-loop.** E03's negative result is unchanged.

## Do not

- Do not claim precision from the 6-sample spot check.
- Do not leave the Orin advisor/Qwen service running unattended.
- Do not use the generic `bottle` prompt for BE WTR labels.
- Do not commit raw frames, overlays, masks or weights.
