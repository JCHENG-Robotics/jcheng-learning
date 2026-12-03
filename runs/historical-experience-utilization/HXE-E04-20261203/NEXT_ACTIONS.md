# Next actions — HXE-E04-20261203

## P0

1. **Add a target-visibility gate to the identity pipeline.** Reject or flag
   episodes where the target colour is absent/dominated by the other product
   (0818 ep2 is the concrete case: Coca-Cola label, foreground Sprite). The
   colour audit is a stopgap; a detector or gripper-centred crop is the general
   replacement.
2. **Use 1-5 shot calibration for a new session.** Zero-shot reverse is 0.617;
   1-shot on 0826 is 0.952 and 5-shot is 0.986. Do not claim symmetric
   zero-shot identity.

## P1

1. **Collect a third 3-class session.** It separates "session shift" from
   "session-pair idiosyncrasy" and validates the calibration recipe. The 0818
   bridge (0.945) is evidence that earlier target-visible data helps, but 0818
   has no BE WTR and 14/54 Coke episodes are not target-safe.
2. **Replace the colour audit with a detector or gripper-centred crop.** The
   colour proxy handles Sprite/Coke but not BE WTR, and it cannot separate
   "both products visible" from "target visible".
3. **Keep the action question closed-loop.** E03's negative result is unchanged;
   do not spend more compute on offline action-MAE or ACT.

## P2

1. **Re-check the 8/42 0902 Coke episodes with mixed red/green views.** The
   forward 0826 -> 0902 result is already 0.852; a target-aware crop may improve
   the few-shot tail, but it is not the reverse blocker.
2. **Latency/ownership.** Measure the frozen probe + 1-shot calibration on the
   Orin/Pi before proposing a runtime surface.

## Do not

- Do not claim symmetric zero-shot cross-session identity; E04 shows the
  reverse needs calibration.
- Do not claim a vision action advantage; E03-A is negative.
- Do not use 0818 as a 3-class session; it has no BE WTR and its Coke wrist
  views are not always target-safe.
- Do not symlink identity and action caches into the same directory.
- Do not commit image caches, features or checkpoints.
