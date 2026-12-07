# HXE-E04 — target visibility and reverse calibration

> Pre-registered protocol `HXE_E04_PROTOCOL.json`. Offline only; no real robot,
> no DDS path, no external upload. JCR-MMR-002 state is a command cache and task labels
> are strings, not measured success.

## 1. Why E04

E03 exposed a directional identity result: 0826 -> 0902 reaches 0.852, but
0902 -> 0826 is 0.617. Two candidate explanations were left open:

1. **Target occlusion**: the 50-90% wrist view does not show the target in some
   episodes (0818 ep2 is the known example).
2. **Session/appearance shift**: the target is visible, but the 0826 features
   sit closer to the wrong 0902 class.

E04 audits visibility and then tests whether the reverse gap can be calibrated.

## 2. E04-A — target-visibility audit

### 2.1 Method

Colour is an independent proxy for the visible product: Sprite is green,
Coca-Cola is red; BE WTR is clear and is not colour-audited. For every identity
cache frame (50-90% wrist), compute the green and red pixel fractions. An
episode is flagged when the target colour is visible in fewer than 50% of
frames, or the other colour dominates in more than 30% of frames.

### 2.2 Results

| session / class | episodes | flagged | mean target-visible frac | mean wrong-dominant frac |
|---|---:|---:|---:|---:|
| 0818 / Coca-Cola | 54 | **14** | 0.984 | 0.206 |
| 0818 / Sprite | 48 | 0 | 1.000 | 0.000 |
| 0826 / Coca-Cola | 41 | 0 | 1.000 | 0.000 |
| 0826 / Sprite | 40 | 0 | 1.000 | 0.000 |
| 0902 / Coca-Cola | 42 | 8 | 1.000 | 0.179 |
| 0902 / Sprite | 42 | 0 | 1.000 | 0.000 |

Two concrete cases:

- **0818 ep2 (Coca-Cola)**: target red fraction 0.006, green fraction 0.223,
  target visible in 1/8 frames, wrong-dominant in 8/8. The wrist view shows the
  foreground Sprite; the Coke is behind it. This validates the exclusion of
  flagged 0818 Coke episodes.
- **0902 Coke flagged episodes**: red is still present (mean 0.09-0.13), but
  green is also strong; these are mixed views, not missing targets.
- **0826 Sprite: 40/40 clean.** The reverse failure is not caused by an
  invisible Sprite.

### 2.3 Verdict

The occlusion hypothesis does not explain the reverse 0826 failure. It does
explain part of the 0818 Coke diagnostic and justifies a target-visibility gate
for any future session. 0826 Sprite remains a session/appearance problem.

## 3. E04-B — reverse calibration

### 3.1 Conditions

- Source: 0902 all, or balanced 42 episodes per class.
- Bridge: 0818 episodes that pass the visibility audit (Sprite all, Coke
  unflagged only).
- Calibration: k episodes per class from the 0826 training pool (k=1/5/10,
  20 draws), with or without 0902.
- Test: 0826 all 131 episodes (1,048 frames), or the E02 34-episode holdout
  (272 frames) for the few-shot runs.

### 3.2 Results

| condition | test samples | macro-F1 | 95% CI | recall (BE WTR / Coke / Sprite) |
|---|---:|---:|---|---|
| 0902 all | 1,048 | 0.617 | 0.574-0.656 | 1.00 / 0.45 / 0.40 |
| 0902 balanced | 1,048 | 0.698 | 0.657-0.735 | 1.00 / 0.75 / 0.36 |
| **0902 balanced + 0818 visible** | 1,048 | **0.945** | 0.927-0.962 | 0.88 / 1.00 / 0.98 |

Few-shot on the 0826 E02 holdout (272 frames):

| calibration | k=1 | k=5 | k=10 |
|---|---:|---:|---:|
| 0902 balanced + k 0826 episodes/class | 0.952 +/- 0.012 | 0.986 +/- 0.005 | 0.990 +/- 0.004 |
| k 0826 episodes/class only | 0.977 +/- 0.022 | 0.999 +/- 0.002 | 1.000 |

### 3.3 Feature-space diagnosis

Class-centroid cosine similarity between sessions:

| | 0902 BE WTR | 0902 Coke | 0902 Sprite |
|---|---:|---:|---:|
| 0826 BE WTR | **0.912** | 0.830 | 0.832 |
| 0826 Coke | 0.855 | **0.880** | 0.826 |
| 0826 Sprite | **0.870** | 0.862 | **0.864** |

The 0826 Sprite centroid is slightly closer to 0902 BE WTR (0.870) than to
0902 Sprite (0.864). This is the geometric form of the reverse confusion: a
linear boundary trained on 0902 puts many 0826 Sprite frames on the BE WTR side.
Coke is better separated (0.880 vs 0.855); BE WTR is the strongest class
(0.912).

### 3.4 Verdict

- The reverse gap is a **session/appearance shift**, not occlusion.
- **One to five calibration episodes per class close it** (1-shot 0.952,
  5-shot 0.986). This is the practical recipe for a new session.
- A target-visible earlier session (0818) also bridges it (0.945), but 0818 is
  not a general 3-class session: it has no BE WTR and 14/54 Coke episodes have
  unusable wrist views.
- The zero-shot reverse result (0.617) remains the honest number; the calibrated
  result is a deployment recipe, not a claim that zero-shot transfer is
  symmetric.

## 3.5 E04-C — crop evaluation

Two label-free crops were tested against the original full wrist image:

- **COCO detector**: YOLOv8n/YOLOv8s (local model store, outside the
  repository) found no reliable bottle detections on the probed 0826/0818 wrist
  frames (5 frames; mostly dog/cat/scissors false positives). Rejected for this
  task; a task-specific detector was not trained.
- **Colour-blob detector**: largest green/red connected component, centre-crop
  fallback; no episode label is used. It is label-free but not class-agnostic:
  in a BE WTR episode it often crops a neighbouring coloured product.
- **Centre crop**: fixed central 70%, no detector.

| condition | reverse balanced | reverse + 0818 | forward 0826->0902 |
|---|---:|---:|---:|
| original full wrist | 0.698 | 0.945 | 0.852 |
| colour-blob crop | 0.671 | 0.825 | 0.767 |
| **centre crop 70%** | **0.827** | **0.946** | **0.869** |

Few-shot (0902 balanced + k 0826 episodes/class, 0826 E02 holdout):

| crop | k=1 | k=5 |
|---|---:|---:|
| original | 0.952 | 0.986 |
| colour-blob | 0.854 | 0.937 |
| **centre** | **0.984** | **0.996** |

The centre crop improves every condition; the colour crop hurts because it
selects coloured neighbours in BE WTR episodes and over-crops some products.
The 0818 bridge remains 0.945-0.946 with original/centre, so the bridge result
is not a crop artefact.

**Verdict:** adopt the centre crop as the simple label-free baseline. A true
target-aware detector (or a gripper-centred crop) is still future work; the
colour blob is not a substitute.

## 4. Implications

- **Identity:** keep the active-wrist + frozen-feature + linear/prototype
  pipeline. For a new session, collect 1-5 episodes per class and calibrate;
  do not assume zero-shot symmetry.
- **View:** add the target-visibility gate before training or deployment. A
  colour audit catches the 0818 ep2 failure; a fixed **centre crop 70%** is the
  best simple label-free input (reverse 0.827, forward 0.869, 1-shot 0.984). A
  detector or gripper-centred crop is the general replacement; COCO bottle
  detection and colour-blob crops were tested and rejected (sections 2 and 3.5).
- **Action:** E03's negative result is unchanged. E04 does not test action.
  The next action test remains closed-loop task success or a designed
  state-counterfactual dataset.
- **Data:** a third 3-class session would separate "session shift" from
  "session-pair idiosyncrasy"; it is not available offline.

## 5. Limits

- The colour audit is a proxy. A frame can contain both products; BE WTR is not
  colour-audited; lighting and label design affect the masks.
- The colour-blob crop is not class-agnostic: it can crop a coloured neighbour
  in a BE WTR episode. COCO bottle detection was not reliable on the wrist
  close-ups. The centre crop 70% is a heuristic, not a target detector.
- The 0818 bridge is a specific earlier session, not a general solution.
- The 0826 few-shot calibration is same-session; it simulates a deployment
  calibration, not a new-session deployment.
- The 0826 E02 holdout is 34 episodes; the few-shot CIs are correspondingly
  wide.
- No real robot, no closed-loop success, no production claim.

## 6. Reproduction

```bash
# identity caches (isolated; do not symlink into a directory another writer uses)
python runs/historical-experience-utilization/HXE-E02-20261203/scripts/hxe_e02_cache.py \
  --raw "<data-root>" --name 0826 --out "<identity-cache>"
python runs/historical-experience-utilization/HXE-E02-20261203/scripts/hxe_e02_cache.py \
  --raw "<data-root>" --name 0902 --out "<identity-cache>"
python runs/historical-experience-utilization/HXE-E02-20261203/scripts/hxe_e02_cache.py \
  --raw "<data-root>" --name 0818 --out "<identity-cache>"

# visibility audit
python scripts/hxe_e04_visibility.py \
  --cache-0818 "<0818.npz>" --cache-0826 "<0826.npz>" --cache-0902 "<0902.npz>" \
  --out "<results>"

# reverse calibration
python scripts/hxe_e04_reverse.py \
  --cache-0818 "<0818.npz>" --cache-0826 "<0826.npz>" --cache-0902 "<0902.npz>" \
  --visibility "<results>/visibility.json" --out "<results>"

# crops and crop evaluation
python scripts/hxe_e04_crop.py \
  --cache-0818 "<0818.npz>" --cache-0826 "<0826.npz>" --cache-0902 "<0902.npz>" \
  --out "<crop-cache>"
python scripts/hxe_e04_crop_eval.py \
  --identity-0818 "<0818.npz>" --identity-0826 "<0826.npz>" --identity-0902 "<0902.npz>" \
  --crop-0818 "<crop-cache>/0818.npz" --crop-0826 "<crop-cache>/0826.npz" \
  --crop-0902 "<crop-cache>/0902.npz" \
  --visibility "<results>/visibility.json" --out "<results>"

# figures
python scripts/hxe_e04_figs.py
```

Data: `data/visibility.json`, `data/reverse.json`, `data/crop_eval.json`.
Figures: `figures/e04_visibility.png`, `figures/e04_reverse.png`,
`figures/e04_centroids.png`, `figures/e04_crops.png`. Raw data, image caches and
features stay outside the repository.
