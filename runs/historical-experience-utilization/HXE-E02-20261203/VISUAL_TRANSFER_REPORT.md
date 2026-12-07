# HXE-E02 — cross-session product identity with an active-wrist view

> Pre-registered protocol `HXE_E02_PROTOCOL.json`. Offline only; no real robot,
> no DDS path, no external upload. The JCR-MMR-002 state is a command cache and the task
> labels are strings, not measured success.

## 1. Why E02 exists

HXE-E01 reported that vision carried in-session product identity (macro-F1
0.557) but not cross-session identity (0.133, equal to its majority baseline),
and that vision gave no action advantage. The E01 inputs were:

- object model: the **full front frame** at 64x64;
- action model: front plus **wrist_left**.

Two audits before E02 changed the interpretation:

1. **The front frame is ambiguous.** In 0826 and 0902 the front camera sees
   Sprite, Coca-Cola and the water bottle at the same time. The episode label
   names the pick target, not the only object in the image. A full-frame
   classifier can learn target position, arm pose or shelf layout instead of
   product appearance.
2. **The active wrist is wrist_right.** Every one of the 181 0826 episodes and
   226 0902 episodes actuates only the right gripper (left gripper range 0.0,
   right gripper range ~1.0). E01 used wrist_left for every action sample.
3. **The E01 cross set is not balanced.** 0902 episodes 0-19 are 50%
   Coca-Cola, 25% BE WTR, 25% Sprite; the E01 "majority" baseline is the 0826
   training majority (BE WTR), not the cross-set majority.

The active right-wrist view at 50-90% of the episode shows the target label at
close range (Sprite green, Coca-Cola red, BE WTR transparent). E02 therefore
tests whether the cross-session failure is a view/protocol defect rather than a
limit of visual identity.

## 2. Protocol

| item | value |
|---|---|
| train | 0826, BE WTR 50 / Coca-Cola 41 / Sprite 40 episodes; lemon tea excluded |
| in-session test | 0826, stratified episode holdout (97 train / 34 test episodes) |
| cross-session test | 0902, balanced 42 episodes per class; 21 calibration / 21 held-out per class |
| view | `observation.images.wrist_right` (active gripper arm); `front` is the control |
| sampling | 8 frames per episode, linspace(0.50, 0.90) of the episode |
| representation | frozen ImageNet ResNet18 (fc removed, global average pool) |
| classifiers | balanced logistic regression; class-mean cosine prototype |
| baseline | E01-style 3-conv CNN trained from scratch on 64x64 wrist images |
| metrics | macro-F1, per-class recall, confusion matrix, episode-bootstrap 95% CI |
| seeds | scratch CNN 0/1/2; few-shot 20 calibration draws |

The protocol was frozen before any E02 model was trained. The E01 model and the
E02 model use different inputs, so this is a protocol correction, not a
hyperparameter search.

## 3. Results

### 3.1 In-session (0826 holdout)

| condition | macro-F1 | accuracy |
|---|---:|---:|
| wrist + ResNet18 linear | **1.000** | 1.000 |
| front + ResNet18 linear | 0.976 | 0.978 |
| wrist + prototype | 0.997 | 0.996 |
| wrist + scratch CNN (mean of 3 seeds) | 0.998 | 0.998 |

In-session, both views work. The front frame is slightly weaker but not
collapsed; this is the regime where a layout shortcut is still available.

### 3.2 Cross-session (0826 -> 0902 holdout)

| condition | macro-F1 | 95% CI | per-class recall (BE WTR / Coke / Sprite) |
|---|---:|---|---|
| front + ResNet18 linear | 0.167 | 0.122-0.209 | 0.97 / 0.01 / 0.00 |
| **wrist + ResNet18 linear** | **0.847** | 0.807-0.880 | 0.92 / 0.85 / 0.77 |
| **wrist + prototype** | **0.889** | 0.851-0.920 | 0.98 / 0.85 / 0.84 |
| wrist + scratch CNN | 0.788 / 0.815 / 0.847 (seeds 0/1/2) | 0.74-0.88 (per-seed CI) | 0.97-1.00 / 0.72-0.77 / 0.64-0.79 |
| wrist + front concatenated | 0.215 | 0.164-0.272 | 1.00 / 0.05 / 0.02 |

The balanced majority baseline is 0.167. The front model is exactly at that
baseline: it predicts BE WTR for 498/504 frames, and its correct recalls are
163/168 BE WTR, 1/168 Coca-Cola and 0/168 Sprite. The wrist view is 5.1x the
majority baseline, and the prototype reaches 0.889. Concatenating the front
frame destroys the wrist signal (0.215), so the front view is not merely
uninformative here; it is actively harmful.

### 3.3 Few-shot calibration on the new session

| shots per class (0902) | linear macro-F1 | prototype macro-F1 |
|---:|---|---|
| 1 | 0.892 +/- 0.023 | 0.880 +/- 0.026 |
| 5 | **0.965 +/- 0.009** | 0.927 +/- 0.015 |
| 10 | 0.979 +/- 0.007 | 0.936 +/- 0.007 |

Five calibration episodes per class, with the frozen representation, recover
most of the remaining gap. This is a practical deployment recipe for a new
session: five short demonstrations per SKU, not a new model.

## 4. Verdict

**Cross-session product identity is established at this scale when the input is
the active wrist near the grasp.** The E01 result was a view/protocol defect:
the full front frame carried a session-specific layout shortcut, and the action
model used the non-grasping wrist. With the right view, a frozen ImageNet
representation transfers at 0.847 macro-F1, a cosine prototype at 0.889, and
5-shot calibration at 0.965. A scratch CNN also transfers (0.817), so the view
is the dominant factor; the frozen representation adds a small, consistent
gain.

This result does **not** establish an action advantage. E02 only tests product
identity. The E01 action comparison remains confounded by the command-cache
state and the wrong wrist; a separate action protocol is required (see
`NEXT_ACTIONS.md`).

## 5. Limits

- Task labels are episode-level strings; there is no per-frame instance
  annotation and no measured task success.
- The 50-90% window is a heuristic, not a detected grasp event. Some frames may
  show the object after release or the shelf without the target.
- 0826 and 0902 may differ in camera, lighting, shelf layout and physical
  object instances. A successful transfer is evidence of appearance-based
  identity, not of instance-level recognition.
- The cross-session test is a single pair of sessions (0826 -> 0902). A
  leave-one-session-out run on 0814/0817/0818 is the next robustness check.
- The object classifier can read the printed label. That is legitimate product
  appearance, but it is not evidence of fine-grained instance identity or of
  handling unlabelled products.
- Offline and local-only; no closed-loop, real-robot or production claim.

## 6. Reproduction

```bash
# 1. build the active-wrist cache (outside the repository)
python scripts/hxe_e02_cache.py --raw "<data-root>" --name 0826 --out "<cache>"
python scripts/hxe_e02_cache.py --raw "<data-root>" --name 0902 --out "<cache>"

# 2. run the frozen-feature and few-shot experiment
python scripts/hxe_e02_train.py --cache-dir "<cache>" --out "<results>" --device cuda

# 3. render the figures
python scripts/hxe_e02_figs.py
```

Data: `data/results.json`. Figures: `figures/e02_cross_session.png`,
`figures/e02_few_shot.png`, `figures/e02_confusion.png`. The image cache and
feature file stay outside the repository.
