# HXE-E01 — when does vision actually matter?

> Pre-registered protocol `HXE_E01_PROTOCOL.json`; amendment recorded before any
> model was trained. Offline only; the JCR-MMR-002 state is a command cache and task
> labels are strings, not measured success.

## 1. Protocol

| item | value |
|---|---|
| object task | BE WTR / Coca-Cola / Sprite (lemon tea excluded; absent from the test sessions) |
| object split | stratified episode split on 0826 (every 4th episode held out); cross-session 0902 |
| action task | 0826-200 ep 0–179 train, 180–199 test, 0902 0–19 cross; future 8 actions |
| conditions | vision (front+wrist+state), no-vision (state), shuffled-vision (images permuted in training), action-history (10 past actions) |
| seeds | 0, 1, 2 |
| metrics | object macro-F1; action MAE h1/h8; gripper-event macro-F1; arm selection; direction; latency |

Amendment: the original 0–140/141–180 split was invalid because episodes
141–180 are all lemon tea; a stratified every-4th-episode split preserves the
three shared classes. No model had been trained at that point.

## 2. Object semantics

| condition | test macro-F1 | cross-session macro-F1 |
|---|---|---|
| vision (normal) | **0.557 ± 0.007** | 0.133 |
| shuffled vision | 0.178 (majority) | 0.133 |
| majority baseline | 0.178 | 0.133 |

Normal vision carries **in-session product identity** (0.557 vs 0.178), while
shuffled images collapse to the majority. **Cross-session transfer is not
established**: all conditions return the majority F1 (0.133) on 0902. This is a
session/camera shift limitation of the small model, not evidence that product
semantics are absent.

## 3. Action, gripper, arm and direction

| condition | MAE h8 | gripper F1 | arm acc | direction acc |
|---|---|---|---|---|
| vision (front+wrist+state) | 0.1206 ± 0.002 | 0.299 | 1.0 | 1.0 |
| no-vision (state) | **0.0666 ± 0.005** | **0.426** | 1.0 | 1.0 |
| shuffled vision | 0.1266 ± 0.003 | 0.338 | 1.0 | 1.0 |
| action history | 0.0787 ± 0.004 | 0.404 | 1.0 | 1.0 |

- Vision is **worse than state-only and action-history** at h8.
- Shuffled vision is as good as (slightly worse than) normal vision, and shuffling
  the test images does not degrade the vision model (h8 0.119–0.123). The model is
  not using the visual content for action prediction.
- Arm and direction accuracy are **1.0 in every condition**; the test set is
  dominated by right-arm motion and a consistent direction, so these metrics are
  non-informative here. They are reported, not used as evidence.

## 4. Verdict

**Vision matters for in-session product identity; it does not provide a usable
action or gripper advantage over the command state/action history at this scale.
Cross-session object semantics are not established.**

This is consistent with the HXI-E03 result (the command cache dominates
one-step action prediction) and argues against scaling ACT as a way to
"discover" visual value. A future visual policy needs a task-success/closed-loop
signal or a harder semantic task, not more action-MAE training.

## 5. Limitations

- 1,080 train / 120 test / 120 cross action samples; small and CPU-trained.
- 0826-200 and 0902 are right-arm-only for grasping; arm-selection labels are
  imbalanced.
- The object model is a small CNN at 64×64; the cross-session failure may be
  capacity or domain shift, not a fundamental impossibility.
- No closed-loop task success; no real robot.

Data: `data/vision_contribution.json`; protocol:
`HXE_E01_PROTOCOL.json`.
