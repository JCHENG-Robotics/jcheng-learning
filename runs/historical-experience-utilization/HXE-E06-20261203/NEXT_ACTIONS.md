# Next actions — HXE-E06-20261203

## P0

1. **Capture the third 3-class session per `THIRD_SESSION_PROTOCOL.md`.** This
   requires a separate, explicit, per-session operator authorization; do not
   trigger capture or motion from CI, scripts or an unattended run.
2. **Run the offline checker on the captured root before any training.** Fix
   counts/cameras/calibration before spending GPU time.

## P1

1. **Run the E04 visibility audit on the new session** and exclude flagged
   episodes; then run the E05 centre50 evaluation.
2. **Evaluate zero-shot and 1/5-shot calibration** with the exact E05 pipeline.
   Acceptance: zero-shot >=0.80, per-class >=0.70; 5-shot >=0.95, per-class
   >=0.85; flagged <=10%.
3. **Report per-class, not only macro-F1**; the forward Sprite recall is the
   weakest class in E05 (0.777).

## P2

1. **Task-specific detector.** YOLO-World (`yolov8s-worldv2.pt`) is downloaded,
   but it needs a 338 MB CLIP ViT-B/32 download that was not completed (slow
   network). A task-specific detector remains the general solution for
   unlabelled/off-centre products; pseudo-label boxes are the fallback.
2. **Action closed-loop.** E03's negative result is unchanged; do not spend more
   compute on offline action-MAE or ACT.

## Do not

- Do not claim the third session exists or that the protocol was executed.
- Do not capture or move the robot without a fresh operator authorization.
- Do not commit raw data, manifests with personal data, caches or weights.
- Do not use 0818 as a 3-class session.
