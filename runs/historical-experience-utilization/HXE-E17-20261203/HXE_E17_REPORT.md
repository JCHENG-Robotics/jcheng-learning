# HXE-E17 — BE WTR fallback on the unknown frames

> Offline only. No robot motion, no DDS, no device access. The Orin services were
> stopped after the run.

## 1. Setup

- Input: E16 `unknown` frames (10 in 0826, 12 in 0902).
- Fallback: SAM3 `transparent glass bottle` + SKU-specific Qwen judge, p_yes 0.8.
- If accepted -> BE WTR; otherwise keep the E16 top-1/unknown.

## 2. Results

| session | unknown | accepted BE WTR | baseline F1 | fallback F1 | BE WTR recall |
|---|---:|---:|---:|---:|---:|
| 0826 | 10 | 2 | 0.9312 | 0.9312 | 0.80 -> 0.80 |
| 0902 | 12 | 3 | 0.8359 | **0.8400** | 0.55 -> 0.60 |

0902's three accepts were two correct BE WTR and **one Sprite false accept**;
Sprite recall dropped from 1.00 to 0.95. 0826's two accepts were correct BE WTR
but did not change the baseline (top-1 already had them).

Most remaining unknowns are NO_MASK/SKIP: the clear-glass prompt finds nothing
on many Coke/Sprite frames, and some BE WTR frames still fail the 0.8 gate.

## 3. Verdict

**The BE WTR prompt fallback is marginal and introduces a false accept.** It adds
+0.004 macro-F1 on 0902 and nothing on 0826. This line is at diminishing
returns; do not keep adding prompts/thresholds.

The honest state:

- top-K + centre-IoU + DINO ViT-S: 0.915 / 0.837.
- Qwen verification: an abstention gate (accepted accuracy 94%/83%; coverage
  83%/80%).
- BE WTR remains 0.80/0.55.
- The remaining errors are transparent-bottle detection/representation, not a
  prompt-wording problem.

## 4. Next

1. **Stop prompt engineering for BE WTR.** Use `unknown` + operator review, or
   collect a third session / manual BE WTR labels.
2. **DINOv3** only if the gated request is approved; it may improve the
   representation, but the BE WTR failure is also a detection/crop issue.
3. Do not claim the BE WTR path is solved.

## 5. Limits

- 22 unknown frames only.
- One fallback prompt, one judge threshold.
- No human review of the remaining unknowns.
