# Next actions — HXE-E07-20261203

## P0

1. **Keep centre50 as the identity baseline.** The pseudo-label detector is
   0.522/0.653 episode macro-F1 vs 0.890/0.984 for centre50; do not replace it.
2. **Do not treat BE WTR pseudo-labels as sufficient.** The detector's BE WTR
   episode recall is 0.00 forward / 0.16 reverse despite in-session mAP 0.995.

## P1

1. **Manual or semi-manual BE WTR boxes/segmentation.** The clear bottle is the
   failure mode. A small boxed set (e.g., 10-20 episodes/class) or a
   clear-bottle segmentation heuristic is needed before retraining a detector.
2. **Hybrid detector + centre50 classifier.** Use the detector for Coca-Cola and
   Sprite (episode recall 0.95-1.00) and fall back to centre50 for BE WTR, with a
   calibrated confidence gate. Evaluate on 0826/0902 before any claim.
3. **Third session** to separate a session effect from a BE WTR class effect.

## P2

1. **YOLO-World** remains deferred: `yolov8s-worldv2.pt` is downloaded, but the
   338 MB CLIP ViT-B/32 download did not finish (~0.6 MB/s). A task-specific
   text-prompt detector may be a better route than central-box pseudo-labels.
2. **Action closed-loop.** E03's negative result is unchanged.

## Do not

- Do not claim the pseudo-label detector improves identity; it does not.
- Do not claim BE WTR detection works; it fails across sessions.
- Do not commit datasets, weights, detections or caches.
- Do not use 0818 as a 3-class session.
