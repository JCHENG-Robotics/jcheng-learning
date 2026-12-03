# Next actions — HXE-E04-20261203

## P0

1. **Add a target-visibility gate and use the centre crop 70%.** The colour
   audit catches 0818 ep2; the centre crop is the best label-free input
   (reverse 0.827, forward 0.869, 1-shot 0.984). Do not use the colour-blob
   crop: it selects coloured neighbours in BE WTR episodes. COCO YOLOv8n/s
   bottle detection was not reliable on the probed wrist frames.
2. **Use 1-5 shot calibration for a new session.** Zero-shot reverse is 0.617
   (0.827 with the centre crop); 1-shot on 0826 is 0.984 and 5-shot is 0.996.
   Do not claim symmetric zero-shot identity.

## P1

1. **Collect a third 3-class session.** It separates "session shift" from
   "session-pair idiosyncrasy" and validates the calibration recipe. The 0818
   bridge (0.945) is evidence that earlier target-visible data helps, but 0818
   has no BE WTR and 14/54 Coke episodes are not target-safe.
2. **Replace the centre crop with a target-aware detector or gripper-centred
   crop.** The centre crop is a heuristic; it raises reverse to 0.827 but Coke
   recall drops to 0.55 in the balanced-reverse condition. A real target-aware
   crop should recover both. COCO and colour-blob were rejected; a task-specific
   detector or gripper geometry is the next attempt.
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
