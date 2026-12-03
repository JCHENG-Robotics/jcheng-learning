# HXE-E12 — BE WTR box-set export

> Offline export only. No robot motion, no DDS, no device access. The images and
> labels are outside the repository.

## What was exported

The 140 accepted BE WTR frames from E11 were exported as a human-correctable
detection set:

- 140 JPEG images (224x224) and 140 YOLO labels;
- COCO `coco.json` for CVAT / Label Studio;
- `manifest.json` with provenance (session/episode/frame, SAM3 score, judge);
- `boxes.csv` for quick inspection;
- `classes.txt` (`BE WTR`);
- `README.md` with correction instructions.

Output root (operator side, not committed):
`<data-root>/hxe-e12-20261203/be_wtr_boxes/`

## Validation

| item | value |
|---|---:|
| images | 140 |
| labels | 140 |
| episodes | 25 |
| skipped | 0 |
| bbox area min / median / max | 0.077 / 0.371 / 0.478 |
| label-like boxes (<15% area) | **17** |
| medium boxes (15-30%) | 22 |
| whole-bottle boxes (>=30%) | 101 |

The contact sheet shows the inconsistency: some boxes cover the whole clear
bottle, others only the `BE WTR` label/text. **These are SAM3 pseudo-boxes, not
ground truth.** They must be corrected before training; E11 showed that using
them uncorrected degrades Coke recall.

## Correction workflow

1. Open `images/` with labelImg and `classes.txt`, or import `coco.json` into
   CVAT / Label Studio.
2. Keep **one box per image** around the whole clear BE WTR bottle; exclude
   Coke/Sprite/background and the gripper.
3. If the target is not visible (or only a label fragment), delete the box or
   mark the image as negative.
4. Export corrected YOLO/COCO back to the same `labels/` / `coco.json`.

## Next

- Retrain the forward detector with the **corrected** BE WTR boxes; target
  BE WTR episode recall >=0.5 and overall near centre50 0.890.
- If it still fails, stop detector work and use centre50 + visibility gate +
  1-5 shot calibration.
- Do not train on the uncorrected SAM3 boxes.

## Boundary

This is a pseudo-box export for human correction, not a verified detection
dataset. No human correction has been applied yet. Images, labels, COCO and the
box set stay outside the repository; only the exporter, manifest, summary and
instructions are committed.
