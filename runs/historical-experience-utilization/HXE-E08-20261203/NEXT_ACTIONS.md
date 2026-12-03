# Next actions — HXE-E08-20261203

## P0

1. **Do not use the current advisor with generic `bottle` for BE WTR labels.**
   It can mask the wrong bottle and Qwen still accepts it. Use
   `transparent glass bottle` only for SAM3 and add a SKU-specific Qwen judge.
2. **Modify the advisor to separate `sam_prompt` and `judge_query`.** A
   user-writable copy of `server.py` is enough; keep SAM3+Qwen on the Orin, no
   robot/DDS. Multi-mask output is the next step after that.

## P1

1. **BE WTR labeling batch.** Run 20 episodes/class with
   `transparent glass bottle` + SKU-specific judge; spot-check 20-30 masks;
   estimate coverage and precision. If precision >=80%, use the accepted
   masks/boxes as BE WTR labels for E07 retraining.
2. **Hybrid fallback.** Detector for Coca-Cola/Sprite + centre50 for BE WTR,
   calibrated confidence gate. Compare with centre50 alone before claiming.
3. **Manual/semi-manual BE WTR boxes** remain the safe fallback if the
   Qwen+SAM3 batch does not reach precision.

## P2

1. **Third session** (E06 protocol) to test whether BE WTR is a class or a
   session problem.
2. **Action closed-loop.** E03's negative result is unchanged.

## Do not

- Do not claim Qwen's `p_yes` is a SKU-level target judgment; it is
  category-level.
- Do not claim SAM3 solves BE WTR; it is prompt-sensitive and currently 2/4 in
  the probe.
- Do not leave the Orin advisor running unattended; start/stop manually.
- Do not commit raw frames, overlays, masks or weights.
