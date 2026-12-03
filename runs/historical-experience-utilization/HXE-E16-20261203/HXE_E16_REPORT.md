# HXE-E16 — Qwen verification of the selected crop

> Offline only. No robot motion, no DDS, no device access. The Orin Qwen/judge
> services were stopped after the batch.

## 1. Setup

- Input: E15 top-K result; choose the centre-IoU candidate (the E15 best
  selection), no SAM3 rerun.
- For each selected crop, ask Qwen (`Qwen3-VL-8B`, T1 yes/no + logprobs):
  1. "is it the DINO top-1 product?";
  2. if no, "is it the DINO top-2 product?";
  3. otherwise mark `unknown` (the `qwen_top2` metric keeps top-1 as fallback).
- 60 frames/session (20 episodes/class, last frame); min p_yes 0.8.

## 2. Results

| session | baseline centre-IoU | qwen top2 | coverage | accepted accuracy | unknown |
|---|---:|---:|---:|---:|---:|
| 0826 | 0.915 | **0.931** | 83.3% | 94.0% | 10 |
| 0902 | 0.837 | 0.836 | 80.0% | 83.3% | 12 |

Per-class is unchanged for BE WTR: 0.80 (0826) / 0.55 (0902). Coke/Sprite are
already 1.0/0.95+, so Qwen has little to correct.

Qwen accepted top-1 on 49/60 (0826) and 46/60 (0902); it accepted top-2 on 1
and 2 frames; only 1 frame per session was a top1-wrong/top2-correct fix.

## 3. Verdict

**Qwen is a useful abstention/quality gate, not an accuracy booster.** It raises
accepted accuracy to 94%/83% by rejecting 17-20% of frames, but it does not fix
the BE WTR gap and it reduces coverage. The correct use is:

- return `unknown` for low-confidence/low-p_yes frames and let the operator
  decide, or
- use a BE WTR-specific prompt/fallback when Qwen rejects the top candidates.

Do not claim Qwen verification improves macro-F1; on 0902 it is flat.

## 4. Limits

- 60 frames/session, last frame only.
- At most two Qwen queries per frame; p_yes threshold 0.8.
- DINOv2 ViT-S; DINOv3 still gated.
- No real robot, no closed-loop success.
