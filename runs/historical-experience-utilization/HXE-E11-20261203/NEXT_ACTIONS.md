# Next actions — HXE-E11-20261203

## P0

1. **Stop the SAM3-pseudo-label detector expansion.** 140 labels moved BE WTR
   0.19 -> 0.21 but degraded Coke 1.00 -> 0.76 and overall 0.671 -> 0.611.
   The transparent-bottle boxes include background products; more of them do not
   fix the class confusion.
2. **Keep centre50 + target-visibility gate + 1-5 shot calibration** as the
   identity baseline (forward 0.890, reverse 0.984, 1-shot 0.997, 5-shot 1.000).

## P1

1. **Manual/semi-manual clean BE WTR boxes** that exclude the Coke/Sprite
   background, or a segmentation mask with background suppression, if a
   detector is still required.
2. **Hybrid** detector (Coca-Cola/Sprite) + centre50 (BE WTR) must be re-evaluated
   from scratch: E11's Coke degradation means the detector side is not reliable
   enough to assume it helps.
3. **Third session** (E06 protocol) to separate class and session effects.

## P2

1. **Action closed-loop.** E03's negative result is unchanged.
2. **Orin operations:** the first E11 attempt lost 100 frames to an SSH-tunnel
   drop; the retry used direct LAN access and per-frame JSONL checkpointing.
   Keep both for any future Orin batch.

## Do not

- Do not claim the detector is solved; BE WTR is 0.214.
- Do not use SAM3 transparent-bottle boxes as clean BE WTR labels without
  background suppression.
- Do not leave the Orin advisor/Qwen service running unattended.
- Do not commit raw frames, overlays, masks, datasets or weights.
