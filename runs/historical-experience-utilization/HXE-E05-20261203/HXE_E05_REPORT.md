# HXE-E05 — label-free crop grid

> Pre-registered protocol `HXE_E05_PROTOCOL.json`. Offline only; no real robot,
> no DDS path, no external upload. JCR-MMR-002 state is a command cache and task labels
> are strings, not measured success.

## 1. Question

E04 adopted a fixed centre-70% crop (reverse 0.827, forward 0.869, 1-shot
0.984). E05 asks whether a gripper-centred crop (bottom-centred, or a tighter
centre) does better, without using the episode label to select the crop.

## 2. Protocol

Six fixed, label-free crops of the 224x224 active-wrist image:

| crop | x range | y range |
|---|---|---|
| full | 0-100% | 0-100% |
| centre70 | 15-85% | 15-85% |
| **centre50** | **25-75%** | **25-75%** |
| bottom70 | 15-85% | 30-100% |
| bottom55 | 22.5-77.5% | 45-100% |
| top70 | 15-85% | 0-70% |

Data and splits: active wrist_right, 8 frames in 50-90% per episode; frozen
ImageNet ResNet18 + balanced logistic regression; reverse 0902 balanced 42/class
-> 0826 all; forward 0826 all -> 0902 42/class; 1/5-shot 0902 balanced + k 0826
episodes/class -> 0826 E02 holdout (20 draws). 0818 target-visible bridge as in
E04.

## 3. Results

| crop | reverse balanced | forward 0826->0902 | 1-shot | 5-shot |
|---|---:|---:|---:|---:|
| full | 0.698 | 0.852 | 0.952 | 0.986 |
| centre70 | 0.837 | 0.868 | 0.972 | 0.998 |
| **centre50** | **0.984** | **0.890** | **0.997** | **1.000** |
| bottom70 | 0.591 | 0.867 | 0.975 | 0.998 |
| bottom55 | 0.674 | 0.841 | 0.948 | 0.992 |
| top70 | 0.665 | 0.859 | 0.915 | 0.983 |

Reverse-balanced 95% CI: centre50 0.974-0.993; centre70 0.805-0.870; full
0.657-0.735.

Per-class recall, centre50:

| direction | BE WTR | Coca-Cola | Sprite |
|---|---:|---:|---:|
| reverse balanced | 0.988 | 0.982 | 0.984 |
| forward 0826->0902 | 0.943 | 0.952 | 0.777 |
| 1-shot reverse | 0.999 | 0.992 | 1.000 |
| 5-shot reverse | 1.000 | 0.999 | 1.000 |

The 0818 target-visible bridge with centre50 is 0.955 (BE WTR 0.88, Coke 1.0,
Sprite 1.0), similar to the E04 full-image bridge (0.945).

## 4. Interpretation

- **Tighter centre wins; gripper-centred bottom crops lose.** Bottom crops
  include the fingers/table and cut the label; top crops miss the lower object.
  The active-wrist image is already object-centric, and the printed label/logo
  is the strongest identity cue.
- **centre50 is label-centric.** It likely keeps the product label centred; this
  is legitimate product appearance, but it is not evidence of handling
  unlabelled, wrapped or heavily occluded products.
- **The result is consistent across directions and calibration.** Reverse goes
  from 0.698 to 0.984; forward from 0.852 to 0.890; 1-shot from 0.952 to 0.997.
  This is a better simple baseline than the E04 centre70.
- **It is still not a detector.** A fixed centre crop can miss an off-centre
  target; a task-specific detector or gripper-centred geometry is still the
  general solution.

## 5. Verdict

**ADOPT centre50 as the identity crop baseline.** Update the E04 recommendation
from centre70 to centre50. Keep the target-visibility gate: 0818 ep2 still fails
because the foreground object is a Sprite while the label is Coca-Cola.

## 6. Limits

- All crops are fixed geometric heuristics; no detector, no tracking.
- centre50 may crop the printed label; unlabelled products or a different label
  layout may fail.
- The few-shot calibration is same-session (0826 calibration episodes, 0826
  holdout), not a new-session deployment.
- No real robot, no closed-loop task success, no production claim.

## 7. Reproduction

```bash
# identity caches (isolated; do not symlink into a directory another writer uses)
python runs/historical-experience-utilization/HXE-E02-20261203/scripts/hxe_e02_cache.py \
  --raw "<data-root>" --name 0826 --out "<identity-cache>"
python runs/historical-experience-utilization/HXE-E02-20261203/scripts/hxe_e02_cache.py \
  --raw "<data-root>" --name 0902 --out "<identity-cache>"
python runs/historical-experience-utilization/HXE-E02-20261203/scripts/hxe_e02_cache.py \
  --raw "<data-root>" --name 0818 --out "<identity-cache>"

# crop grid
python scripts/hxe_e05_crop_grid.py \
  --cache-0818 "<0818.npz>" --cache-0826 "<0826.npz>" --cache-0902 "<0902.npz>" \
  --visibility "<visibility.json>" --out "<results>"

# figures
python scripts/hxe_e05_figs.py
```

Data: `data/crop_grid.json`. Figure: `figures/e05_crop_grid.png`. Raw data,
image caches and features stay outside the repository.
