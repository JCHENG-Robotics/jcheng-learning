# HXE-E03 — session-held-out identity and state-ambiguous action

> Pre-registered protocol `HXE_E03_PROTOCOL.json`. Offline only; no real robot,
> no DDS path, no external upload. JCR-MMR-002 state is a command cache and the task
> labels are strings, not measured success.

## 1. Questions

E02 established that the active right-wrist view carries product identity from
0826 to 0902 (0.847 macro-F1; 5-shot 0.965). E03 tests the two limits E02 left
open:

- **E03-A (action):** does the same active-wrist view improve action prediction
  on a state-ambiguous subset, where the command state alone is least
  informative?
- **E03-B (identity):** does the E02 identity result survive session-held-out
  training in both directions?

## 2. Session audit

| session | episodes | shared classes | gripper | eligible |
|---|---:|---|---|---|
| 0818 | 102 | Coca-Cola 54 / Sprite 48 | right only | 2-class diagnostic only |
| 0826 | 181 | BE WTR 50 / Coca-Cola 41 / Sprite 40 / lemon 50 | right only | 3-class |
| 0902 | 226 | BE WTR 142 / Coca-Cola 42 / Sprite 42 | right only | 3-class |
| 0814 | 17 | Coca-Cola only | left 8 / right 9 | no |
| 0817 | 29 | Coca-Cola only | left 15 / right 14 | no |
| 0813/0815 | 123/117 | no shared task labels | mixed | no |

Two audit findings matter:

1. **0818 cannot be a 3-class fold** (no BE WTR). It is also not target-safe in
   the active wrist view: episode 2 is labelled Coca-Cola, but the 50-90% wrist
   frames show a foreground Sprite; the Coke is behind it. It is therefore a
   2-class diagnostic only and is excluded from the 3-class claim.
2. **The active wrist is right for 0826/0902**, as in E02. 0818 is also
   right-only; 0814/0817 mix arms and are not used.

## 3. E03-A — action on a state-ambiguous subset

### 3.1 Protocol

- Train: 0826, 97 episodes (970 samples); test: 0902 held-out 63 episodes
  (630 samples), 10 frames per episode over 10-90%.
- Inputs: current 16-D state, past 10 actions, next 8 actions; wrist_right and
  front images at 224x224.
- Models: state MLP, action-history MLP, wrist+state MLP, wrist+state+history
  MLP, front+state MLP, shuffled-wrist control; Ridge controls for the same
  inputs.
- Ambiguity (primary, pre-registered): top quartile of per-sample h8 error from
  the state-only MLP on the 0902 test set. 158/630 samples; threshold 0.086 rad.

### 3.2 Results (MAE h8, rad; lower is better)

| condition | full 0902 test | state-ambiguous subset | 95% CI (subset) |
|---|---:|---:|---|
| state (MLP) | **0.074** | **0.110** | 0.107-0.113 |
| action history (MLP) | 0.083 | 0.117 | 0.109-0.124 |
| wrist + state (MLP) | 0.218 | 0.238 | 0.229-0.248 |
| wrist + state + history (MLP) | 0.183 | 0.181 | 0.172-0.192 |
| front + state (MLP) | 0.172 | 0.172 | 0.165-0.178 |
| shuffled wrist + state (MLP) | 0.157 | 0.173 | 0.164-0.183 |
| state (Ridge) | 0.059 | 0.083 | 0.079-0.090 |
| action history (Ridge) | **0.022** | **0.033** | 0.030-0.036 |
| wrist + state (Ridge) | 0.112 | 0.119 | 0.114-0.124 |
| wrist + state + history (Ridge) | 0.061 | 0.068 | 0.065-0.071 |
| front + state (Ridge) | 0.132 | 0.145 | 0.135-0.154 |

- The state-only model is strong; action history is stronger in the linear
  control. Vision is worse than both, on the full set and on the ambiguous
  subset.
- The shuffled-wrist control is not worse than normal wrist (0.157 vs 0.218
  full; 0.173 vs 0.238 ambiguous), so the vision model does not use visual
  content. The negative is not explained by MLP capacity: Ridge shows the same
  direction (wrist+state 0.119 vs state 0.083 on the ambiguous subset;
  wrist+state+history 0.068 vs history 0.033).
- Gripper-event F1 tells the same story: state 0.398, history 0.556, vision
  0.119-0.227.

### 3.3 Is JCR-MMR-002 state-ambiguous at all?

The secondary definition found the nearest cross-class state neighbour in
standardised 16-D state space. The 10th-percentile distance is **1.037**, not a
near-duplicate; there are no pairs with near-identical state. The primary
subset is therefore "high state-only error", not a designed counterfactual
(state held fixed, object changed). JCR-MMR-002 cannot answer the strong form of the
action question.

### 3.4 Verdict

**No vision action advantage on JCR-MMR-002, even with the active wrist and the
high-state-error subset.** The command cache plus action history dominates;
visual features add noise. This is consistent with E01's action result and
with the HXE recommendation: the next action test must be a closed-loop
task-success or a designed state-ambiguous dataset, not more action-MAE
training.

## 4. E03-B — session-held-out identity

### 4.1 Protocol

- Input: active wrist_right, 8 frames in 50-90% of each episode, 224x224.
- Representation: frozen ImageNet ResNet18 + balanced logistic regression.
- Primary folds: hold out 0826 (train 0902) and hold out 0902 (train 0826).
- 2x2 diagnostic for the 0826 direction: train 0902 all vs balanced 42/class;
  test 0826 all vs the E02 34-episode holdout.
- 0818 2-class diagnostic: train 0826+0902 on Coca-Cola/Sprite, test 0818.

### 4.2 Results

| held-out test | train | samples | macro-F1 | 95% CI | recall (BE WTR / Coke / Sprite) |
|---|---|---|---:|---|---|
| 0826 all | 0902 all | 1,048 | 0.617 | 0.574-0.656 | 1.00 / 0.45 / 0.40 |
| 0826 all | 0902 balanced | 1,048 | 0.698 | 0.657-0.735 | 1.00 / 0.75 / 0.36 |
| 0826 E02 holdout | 0902 all | 272 | 0.668 | 0.571-0.740 | 1.00 / 0.51 / 0.48 |
| 0826 E02 holdout | 0902 balanced | 272 | 0.734 | 0.640-0.802 | 1.00 / 0.75 / 0.44 |
| 0902 all (42/class) | 0826 all | 1,008 | **0.852** | 0.827-0.875 | 0.91 / 0.83 / 0.82 |
| 0818 2-class diagnostic | 0826+0902 | 816 | 0.882 | 0.842-0.914 | Coke 0.80 / Sprite 0.97 |

### 4.3 Verdict

- **The forward direction is robust:** 0826 -> 0902 reaches 0.852, matching the
  E02 result (0.847) and passing the 0.70 gate.
- **The reverse direction is not:** 0902 -> 0826 is 0.617 with all 0902 and
  0.698-0.734 with balanced training. Sprite recall is 0.36-0.48, below the
  0.60 per-class gate; the model often predicts BE WTR for 0826 Coke/Sprite.
- **Identity transfer is therefore directional, not symmetric.** The E02 result
  is real for 0826 -> 0902, but it is not yet a general "cross-session identity"
  claim.
- **0818 is excluded from the 3-class claim** (no BE WTR; wrist view can be
  occluded by a foreground Sprite). Its 2-class 0.882 is a diagnostic, not
  evidence of 3-class transfer.

The reverse failure is partly class prior (0902 is 142 BE WTR vs 42+42; balanced
training improves the score) and partly a real Sprite domain gap. The 0826
Sprite wrist views need a view audit before the next round.

## 5. Process note

The first LOSO run was discarded. The action cache was written into the same
filenames as the E02 identity cache through symlinks; `np.savez` followed the
links and overwrote the identity NPZ with action data (1,310/2,260 samples
instead of 1,048/1,808). The final results use freshly rebuilt identity caches
in an isolated directory and explicit per-session paths. The E02 results were
computed before the overwrite and remain valid; the E02 features file and
results JSON are unchanged. The cache-overwrite run is not used anywhere in this
report.

## 6. Reproduction

```bash
# identity caches (isolated; do not symlink into a directory another writer uses)
python runs/historical-experience-utilization/HXE-E02-20261203/scripts/hxe_e02_cache.py \
  --raw "<data-root>" --name 0826 --out "<identity-cache>"
python runs/historical-experience-utilization/HXE-E02-20261203/scripts/hxe_e02_cache.py \
  --raw "<data-root>" --name 0902 --out "<identity-cache>"
python runs/historical-experience-utilization/HXE-E02-20261203/scripts/hxe_e02_cache.py \
  --raw "<data-root>" --name 0818 --out "<identity-cache>"

# action caches
python runs/historical-experience-utilization/HXE-E03-20261203/scripts/hxe_e03_cache.py \
  --raw "<data-root>" --name 0826 --out "<action-cache>"
python runs/historical-experience-utilization/HXE-E03-20261203/scripts/hxe_e03_cache.py \
  --raw "<data-root>" --name 0902 --out "<action-cache>"

# LOSO (explicit paths)
python scripts/hxe_e03_loso.py --cache-0818 "<0818.npz>" \
  --cache-0826 "<0826-identity.npz>" --cache-0902 "<0902-identity.npz>" --out "<results>"

# action
python scripts/hxe_e03_action.py --cache-dir "<action-cache>" --out "<results>"

# figures
python scripts/hxe_e03_figs.py
```

Data: `data/loso.json`, `data/action.json`. Figures: `figures/e03_loso.png`,
`figures/e03_loso_confusion.png`, `figures/e03_action_mlp.png`,
`figures/e03_action_linear.png`. Raw data, image caches and features stay
outside the repository.

## 7. Limits

- JCR-MMR-002 labels are episode-level task strings; no per-frame instance annotation,
  no measured success, no closed-loop signal.
- The 50-90% identity window and the 10-90% action window are heuristics. The
  identity view is not target-safe in every session (0818 ep2 is the concrete
  counterexample).
- The action subset is defined by high state-only error, not a designed
  counterfactual; JCR-MMR-002 has no near-identical state pairs (10th-percentile
  cross-class distance 1.037 standardised units).
- The reverse identity failure may improve with more 0826 Sprite data, a
  target-aware crop, or a third independent session; none of those were
  available here.
- No real robot, no DDS path, no production claim.
