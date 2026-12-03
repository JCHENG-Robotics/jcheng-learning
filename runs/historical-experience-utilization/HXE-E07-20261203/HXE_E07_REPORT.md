# HXE-E07 — task-specific 3-class SKU detector

> Offline only; no real robot, no DDS path, no external upload. The detector is
> trained on **pseudo-labels**, not human boxes.

## 1. Question

E05 adopted a label-centric centre50 crop. Can a task-specific 3-class detector
(YOLOv8n) replace or improve it for product identity?

## 2. Method

- Model: YOLOv8n detection, 3 classes (BE WTR / Coca-Cola / Sprite), 224x224,
  40 epochs, batch 32, pretrained COCO backbone.
- Pseudo-labels (no manual boxes):
  - Sprite: largest green connected component, expanded 1.3x.
  - Coca-Cola: largest red connected component, expanded 1.3x.
  - BE WTR: central 50% box.
  - Fallback: central 50% box.
- Forward: train 0826 (776 images), val 0826 holdout (272), test 0902 balanced
  42/class.
- Reverse: train 0902 with 10 episodes/class held out (1,568 images), val
  10/class (240), test 0826 all.
- Identity evaluation: per-frame detector class (highest confidence) and
  per-episode confidence sum; compared with the E05 centre50 classifier.

## 3. Detection validation (against pseudo-labels)

| model | mAP50 | mAP50-95 | BE WTR | Coca-Cola | Sprite |
|---|---:|---:|---:|---:|---:|
| forward (0826 val) | 0.985 | 0.931 | 0.995 | 0.890 | 0.909 |
| reverse (0902 val) | 0.984 | 0.939 | 0.995 | 0.969 | 0.987 |

The detectors fit the pseudo-labels well in-session. This is not a
human-box detection benchmark.

## 4. Cross-session identity

| direction | level | detector macro-F1 | BE WTR | Coca-Cola | Sprite |
|---|---|---:|---:|---:|---:|
| forward 0826 -> 0902 | frame | 0.580 | 0.11 | 0.88 | 0.96 |
| forward 0826 -> 0902 | episode | 0.522 | **0.00** | 0.95 | 1.00 |
| reverse 0902 -> 0826 | frame | 0.674 | 0.13 | 0.96 | 1.00 |
| reverse 0902 -> 0826 | episode | 0.653 | **0.16** | 1.00 | 1.00 |

Reference (E05 centre50, frame-level):

| direction | macro-F1 | BE WTR | Coca-Cola | Sprite |
|---|---:|---:|---:|---:|
| forward | 0.890 | 0.943 | 0.952 | 0.777 |
| reverse | 0.984 | 0.988 | 0.982 | 0.984 |

## 5. Verdict

**The pseudo-label detector is not a replacement for centre50.** It detects
Coca-Cola and Sprite nearly perfectly at episode level (0.95-1.00), but it
**never identifies the clear BE WTR bottle** (forward episode recall 0.00;
reverse 0.16), despite in-session pseudo-label mAP 0.995. The central-box
pseudo-label teaches the detector where a bottle-like region is, not how to
separate clear water from the coloured products; the class score collapses to
Coke/Sprite at the cross-session test.

The gripper-centred crop was already rejected in E05 (bottom70 reverse 0.591,
bottom55 0.674). The current best identity input remains **centre50** with the
target-visibility gate and 1-5 shot calibration.

A task-specific detector could still be useful, but it needs:

1. **Manual or semi-manual boxes/segmentation for BE WTR** (the clear bottle is
   the failure mode), not a central-box pseudo-label.
2. A **hybrid**: detector for Coca-Cola/Sprite + centre50 classifier for BE WTR,
   with a calibrated confidence gate.
3. A **third session** to test whether the detector's BE WTR failure is a
   session or a class problem.

## 6. Limits

- Pseudo-labels, not human boxes; mAP is measured against those pseudo-labels.
- Detector confidence is not calibrated; the episode aggregation is a simple sum.
- Only 0826 <-> 0902; no third 3-class session.
- No real robot, no closed-loop task success, no production claim.
- Raw datasets, weights and detections stay outside the repository.

## 7. Reproduction

```bash
# pseudo-label datasets (outside the repository)
python scripts/hxe_e07_detector_data.py \
  --cache-0826 "<0826.npz>" --cache-0902 "<0902.npz>" --out "<detector-root>"

# train (forward and reverse)
python scripts/hxe_e07_train.py --detector-root "<detector-root>" \
  --runs "<runs>" --epochs 40 --base-model "<yolov8n.pt>"

# detect and evaluate
python scripts/hxe_e07_detect.py --model "<forward-best.pt>" \
  --cache "<0902.npz>" --mode forward --out "<detections-forward.json>"
python scripts/hxe_e07_detect.py --model "<reverse-best.pt>" \
  --cache "<0826.npz>" --mode reverse --out "<detections-reverse.json>"
python scripts/hxe_e07_eval.py --forward "<detections-forward.json>" \
  --reverse "<detections-reverse.json>" --out "<results>/detector_eval.json"

# figures
python scripts/hxe_e07_figs.py
```

Data: `data/detector_eval.json`, `data/detector_training.json`. Figures:
`figures/e07_detector.png`, `figures/e07_detector_overall.png`.
