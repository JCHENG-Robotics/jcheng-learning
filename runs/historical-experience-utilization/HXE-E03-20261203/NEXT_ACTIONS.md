# Next actions — HXE-E03-20261203

## P0

1. **Stop offline action-MAE as the vision-value test.** E03-A shows no vision
   advantage with the active wrist, on the high-state-error subset, in both MLP
   and Ridge controls; action history dominates. The next action test must be a
   closed-loop task-success protocol or a purpose-built state-counterfactual
   dataset (same state, different object/placement), not more frames or a
   larger ACT.
2. **Audit the 0826 Sprite wrist views.** The 0902 -> 0826 reverse fold is
   0.617; Sprite recall is 0.36-0.48 and many Coke/Sprite frames are predicted
   BE WTR. Check whether the 0826 Sprite target is centred/visible at 50-90%,
   as it was for 0902. Add a target-visibility check before the next identity
   run.

## P1

1. **Target-aware crop.** Replace the fixed 50-90% window with a detector or a
   gripper-centred crop. 0818 ep2 proves the fixed window can show a foreground
   Sprite while the label is Coca-Cola.
2. **Collect a third 3-class session or more 0826 Sprite episodes.** The
   forward 0826 -> 0902 result is solid (0.852); the reverse direction needs
   data, not a new classifier.
3. **Keep 5-shot calibration as the deployment candidate for the forward
   direction.** Validate it on the third session before any runtime claim.

## P2

1. **Balanced training is not enough by itself.** It raises the reverse fold
   from 0.617 to 0.698-0.734, but Sprite recall stays below 0.60. Report
   per-class recall, not macro-F1 alone.
2. **Latency/ownership.** Same as E02: measure the frozen probe on the Orin/Pi
   before proposing a runtime surface.

## Do not

- Do not claim symmetric cross-session identity. E03-B is directional.
- Do not claim a vision action advantage. E03-A is negative.
- Do not use 0818 as 3-class evidence; it has no BE WTR and its wrist view is
  not target-safe.
- Do not symlink identity and action caches into the same directory. The first
  E03 LOSO run was discarded because the action writer followed the symlink and
  overwrote the identity NPZ.
- Do not commit image caches, features or checkpoints.
