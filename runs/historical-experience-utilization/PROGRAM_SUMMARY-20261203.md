# HXE program summary — 2026-12-03 (E02–E17)

> Offline only. JCR-MMR-002 state is a command cache; labels are task strings, not
> measured success. No real-robot motion, no DDS hardware path in any run.

## 1. Program question

The starting owner question was: **vision helps identify products in one
collection session, but cross-session transfer and action-control advantage were
not established — how do we solve it?**

E02–E17 answer it in three tracks: identity, action, and product detection.
For the full chronological process, including failed runs and protocol fixes, see
[HXE_EXPERIMENT_PROCESS-20261204.md](HXE_EXPERIMENT_PROCESS-20261204.md).

## 2. Identity track — the main positive result

| run | result |
|---|---|
| E02 | active right-wrist near-grasp view: 0826 -> 0902 **0.847** (front full frame 0.167) |
| E03 | session-held-out: 0826 -> 0902 0.852, 0902 -> 0826 0.617 (directional) |
| E04 | reverse failure is session/appearance shift, not occlusion; 1-shot 0.952, 5-shot 0.986; 0818-visible bridge 0.945 |
| E05 | **centre50 crop** wins: reverse 0.984, forward 0.890, 1-shot 0.997, 5-shot 1.000 |
| E06 | third-session capture protocol + offline checker (protocol only) |
| E13 | DINOv2 ViT-S operator reference gallery: **0.875 / 0.952** with 2 refs/class |
| E14 | SAM3 generic bottle top-1 crop is worse than centre50 (0.770/0.435) |
| E15 | SAM3 top-5 + **centre-IoU selection**: **0.915 / 0.837** |
| E16 | Qwen verification = abstention gate: accepted accuracy 94%/83%, coverage 83%/80% |
| E17 | BE WTR prompt fallback marginal: 0.931/0.840, one Sprite false accept |

**Best identity recipe:** active wrist -> centre50 or SAM3 top-5 + centre-IoU ->
DINOv2 ViT-S reference match -> Qwen `unknown` gate -> operator review.

## 3. Action track — negative

E03 tested state-only, action-history, wrist+state, wrist+state+history, front,
and shuffled-wrist controls on a high-state-error subset.

- Ambiguous MAE h8: state 0.110, history 0.117, wrist+state 0.238,
  wrist+state+history 0.181; Ridge control: state 0.083, **history 0.033**,
  wrist+state 0.119.
- Shuffled vision is not worse than normal vision; the model does not use image
  content for action.
- JCR-MMR-002 has no near-identical cross-class state pairs (10th-percentile distance
  1.037), so it cannot answer the strong state-counterfactual question.

**Decision:** do not scale ACT or offline action-MAE. The next action test must
be closed-loop task success or a designed state-counterfactual dataset.

## 4. Product-detection track

| run | result |
|---|---|
| E07 | pseudo-label YOLOv8n detector: episode 0.522/0.653; BE WTR 0.00/0.16 |
| E08 | Qwen+SAM3 probe: Coke/Sprite clean; BE WTR prompt-sensitive |
| E09 | target-aware BE WTR batch: 25/40 accepted (62.5%) |
| E10 | gate 0.7 + clear-glass fallback: 51/60 accepted (85%), 20/20 audited; 25 labels retrain 0.671/BE WTR 0.19 |
| E11 | 8-frame expansion: 140/200 accepted (70%); retrain 0.611/BE WTR 0.21, **Coke 0.76** — reject |
| E12 | exported 140 BE WTR boxes as YOLO/COCO for human correction (17 label-like, 101 whole-bottle) |
| E14 | generic SAM3 bottle top-1 crop worse than centre50 |
| E15 | top-K + centre-IoU fixes target selection (0.915/0.837) |
| E16 | Qwen verification = abstention gate, not accuracy boost |
| E17 | BE WTR fallback marginal (+0.004, one false accept) |

**Decision:** the pseudo-label detector is rejected. BE WTR remains the weak
class (0.80/0.55); the bottleneck is transparent-bottle detection/representation,
not prompt wording or model size.

## 5. Backbone comparison (operator references, 2/class)

| backbone | operator -> 0902 | operator -> 0826 |
|---|---:|---:|
| **DINOv2 ViT-S/14** | **0.875** | **0.952** |
| DINOv2 ViT-B/14 | 0.830 | 0.915 |
| SigLIP 2 base | 0.778 | 0.869 |
| DINOv3 | gated (HF awaiting review) | — |

DINOv2 ViT-S is the empirical best. DINOv3 is the only untested "latest"
candidate; access is pending.

## 6. Adoption matrix

- **ADOPT:** active right-wrist near-grasp view; centre50; target-visibility
  gate; 1-5 shot calibration; SAM3 top-5 + centre-IoU selection; Qwen as
  `unknown` gate; DINOv2 ViT-S reference gallery.
- **REJECT:** full-front-frame identity; top-1 generic `bottle`; DINO-only
  candidate selection; pseudo-label detector expansion; SigLIP 2 for BE WTR;
  further BE WTR prompt tuning.
- **INCUBATE:** manual/semi-manual BE WTR boxes (E12 export); DINOv3 when
  approved.
- **BLOCKED:** third 3-class session capture (needs operator authorization);
  closed-loop action test (needs real-robot authorization).

## 7. Open blockers

1. **BE WTR 0.80/0.55** — transparent bottle; needs a third session, manual
   boxes, or a better transparent-object representation.
2. **DINOv3** — HF request is `awaiting review`; all sizes return 403.
3. **Third session** — protocol and checker are ready (E06); execution needs a
   separate per-session operator authorization.
4. **Action advantage** — unresolved; only a closed-loop or designed
   counterfactual dataset can answer it.

## 8. Branch / commit index

| run | branch | head |
|---|---|---|
| E02 | `research/hxe-e02-20261203` | `ebdc93f` |
| E03 | `research/hxe-e03-20261203` | `6ee01fd` |
| E04 | `research/hxe-e04-20261203` | `3580e07` |
| E05 | `research/hxe-e05-20261203` | `2c15cfc` |
| E06 | `research/hxe-e06-20261203` | `060ed10` |
| E07 | `research/hxe-e07-20261203` | `05c4bc1` |
| E08 | `research/hxe-e08-20261203` | `fc5e7a2` |
| E09 | `research/hxe-e09-20261203` | `ae8b808` |
| E10 | `research/hxe-e10-20261203` | `6669e29` |
| E11 | `research/hxe-e11-20261203` | `8120e96` |
| E12 | `research/hxe-e12-20261203` | `4108477` |
| E13 | `research/hxe-e13-20261203` | `3009e94` |
| E14 | `research/hxe-e14-20261203` | `fd9102a` |
| E15 | `research/hxe-e15-20261203` | `4e96ad0` |
| E16 | `research/hxe-e16-20261203` | `487ee6f` |
| E17 | `research/hxe-e17-20261203` | `6af2b09` |

All branches are pushed. Each run directory contains its report, data JSON and
scripts:

```
runs/historical-experience-utilization/HXE-E02-20261203/
...
runs/historical-experience-utilization/HXE-E17-20261203/
```

## 9. Boundaries

- No real-robot motion, DDS hardware path or external upload in E02–E17.
- No task-success claim; JCR-MMR-002 state is a command cache.
- Raw data, images, crops, masks, model weights and caches stay outside the
  repository.
- DINOv2/SigLIP2 weights are in local caches, not the repository.
