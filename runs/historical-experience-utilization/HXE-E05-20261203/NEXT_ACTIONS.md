# Next actions — HXE-E05-20261203

## P0

1. **Adopt centre 50% as the identity crop baseline.** Reverse 0.984, forward
   0.890, 1-shot 0.997, 5-shot 1.000. Replace the E04 centre-70% recommendation
   with centre50 in the next identity run.
2. **Keep the target-visibility gate.** The crop is label-centric; 0818 ep2
   (Coca-Cola label, foreground Sprite) still fails because the visible object
   is the wrong product. A fixed crop cannot recover an occluded target.

## P1

1. **Task-specific detector or label-agnostic crop.** centre50 depends on the
   printed label being centred. A detector/segmentation model for the three SKUs
   (or a gripper-centred crop with a real target-aware rule) is the general
   solution for unlabelled, wrapped or off-centre products. COCO and colour-blob
   were already rejected; this needs task-specific labels/boxes or a stronger
   open-vocabulary detector.
2. **Third 3-class session.** Validate centre50 + 1/5-shot calibration on a new
   session; 0818 is 2-class only and its Coke views are partly occluded.
3. **Closed-loop action.** E03's negative result is unchanged; do not spend more
   compute on offline action-MAE or ACT.

## P2

1. **Latency/ownership.** Measure centre50 + frozen ResNet18 + 1-shot
   calibration on the Orin/Pi before proposing a runtime surface.
2. **Report per-class.** centre50 forward Sprite recall is 0.777; macro-F1
   hides that. Keep the per-class table.

## Do not

- Do not call centre50 a detector or claim robustness to unlabelled products.
- Do not claim symmetric zero-shot identity; the reverse needs calibration.
- Do not claim a vision action advantage; E03-A is negative.
- Do not use 0818 as a 3-class session.
- Do not commit image caches, features or checkpoints.
