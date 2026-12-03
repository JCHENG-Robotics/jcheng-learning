# Next actions — HXE-E12-20261203

## P0

1. **Correct the 140 boxes manually.** One box per image around the whole clear
   BE WTR bottle; exclude Coke/Sprite/background/gripper; delete the box if the
   target is not visible. The 17 label-like and 22 medium boxes need the most
   attention.
2. **Do not retrain on the uncorrected pseudo-boxes.** E11 showed they degrade
   Coke recall.

## P1

1. **Retrain the forward detector** with the corrected labels; target BE WTR
   episode recall >=0.5 and overall near centre50 0.890.
2. **If it still fails**, stop detector work and keep centre50 + visibility gate
   + 1-5 shot calibration (forward 0.890, reverse 0.984, 1-shot 0.997).
3. **Reverse session**: repeat the corrected-label retrain on 0902 only if the
   forward result is viable.

## P2

1. **Third session** (E06 protocol) to separate class and session effects.
2. **Action closed-loop.** E03's negative result is unchanged.

## Do not

- Do not treat the SAM3 boxes as ground truth.
- Do not commit images, labels, COCO, datasets or weights.
- Do not claim a detector improvement before the corrected-label retrain.
