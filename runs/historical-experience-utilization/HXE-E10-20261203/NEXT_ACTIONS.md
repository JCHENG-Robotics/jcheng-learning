# Next actions — HXE-E10-20261203

## P0

1. **Expand SAM3 BE WTR labels to all 8 frames of the accepted episodes.** The
   25-frame retrain moved BE WTR recall 0.00 -> 0.19 and overall 0.522 -> 0.671,
   but the rest of the 0826 BE WTR training frames still use central boxes.
   About 200 frames (25 episodes x 8) is the next step.
2. **Re-run the audit on the expanded set** with a random sample, not the first
   10 accepted; report precision and false accepts.

## P1

1. **Retrain the forward detector** with the expanded BE WTR labels; target
   BE WTR recall >=0.5 and overall near the centre50 reference (0.890).
2. **Retrain the reverse detector** with the 0902 accepted BE WTR labels; the
   E07 reverse BE WTR recall was 0.16.
3. **Hybrid fallback** if the detector still lags: detector for Coca-Cola/Sprite,
   centre50 for BE WTR with a calibrated confidence gate.

## P2

1. **Third session** (E06 protocol) to test whether BE WTR is a class or a
   session problem.
2. **Action closed-loop.** E03's negative result is unchanged.

## Do not

- Do not claim 85% precision; 85% is coverage, precision is a 20-sample audit.
- Do not claim the detector is solved; BE WTR recall is 0.19.
- Do not leave the Orin advisor/Qwen service running unattended.
- Do not commit raw frames, overlays, masks, datasets or weights.
