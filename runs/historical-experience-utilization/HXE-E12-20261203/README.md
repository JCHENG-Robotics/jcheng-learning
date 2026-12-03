# HXE-E12-20261203 — BE WTR box set

Offline export only. No robot motion, no DDS, no device access.

## Result in one line

Exported the 140 accepted E11 BE WTR frames as a YOLO + COCO set for human
correction (140 images, 140 boxes, 25 episodes, 0 skipped). The boxes are
inconsistent — 17 are label-only, 101 are whole-bottle — so they must be
corrected before any retrain.

## Start here

- [HXE_E12_REPORT.md](HXE_E12_REPORT.md)
- [data/be_wtr_box_manifest.json](data/be_wtr_box_manifest.json)
- [data/be_wtr_box_summary.json](data/be_wtr_box_summary.json)
- [scripts/export_be_wtr_boxes.py](scripts/export_be_wtr_boxes.py)

## Box set

Operator-side output (not committed):

```
<data-root>/hxe-e12-20261203/be_wtr_boxes/
  images/           140 x 224x224 JPEG
  labels/           140 YOLO txt (class 0 = BE WTR)
  classes.txt
  coco.json
  manifest.json
  boxes.csv
  README.md
```

## Correction

Use labelImg (YOLO) or CVAT / Label Studio (COCO import). One box per image
around the whole clear BE WTR bottle; exclude Coke/Sprite/background/gripper;
delete the box if the target is not visible. Then retrain and target BE WTR
episode recall >=0.5.

## Boundary

SAM3 pseudo-boxes, not ground truth; no human correction applied yet. Raw
images/labels/COCO stay outside the repository. Centre50 remains the identity
baseline until corrected labels prove otherwise.
