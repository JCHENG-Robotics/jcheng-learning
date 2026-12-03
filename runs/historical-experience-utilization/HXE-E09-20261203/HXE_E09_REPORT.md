# HXE-E09 — target-aware BE WTR labeling batch

> Offline probe only. No robot motion, no DDS, no device access. The Orin
> services were stopped after the batch.

## 1. What changed

The E08 advisor used one prompt for both SAM3 and Qwen. E09 uses a modified
copy (`scripts/sam3_advisor_target.py`):

- `sam_prompt`: `transparent glass bottle` (what SAM3 segments).
- `judge_query`: "BE WTR transparent glass bottle with a white BE WTR label
  (not a green Sprite and not a red Coca-Cola bottle)" (what Qwen judges).
- The server also returns green/red pixel ratios inside the mask, so the client
  can reject a colored bottle.
- Accept rule: `gate=JUDGE`, Qwen `yes`, `p_yes >= 0.8`, green <= 0.05 and
  red <= 0.05.

## 2. Batch

- Sessions: 0826 and 0902; 20 BE WTR episodes per session, evenly spaced; the
  last frame (90% of the episode) of each.
- Service: Qwen3-VL-8B Q4_K_M + SAM3 3.0 1008px bf16 on the AGX Orin (19.12 V
  confirmed); modified advisor on `127.0.0.1:8091`; laptop SSH tunnel.
- 40 requests total.

## 3. Results

| item | value |
|---|---:|
| total | 40 |
| accepted | **25 (62.5%)** |
| 0826 coverage | 10/20 (50%) |
| 0902 coverage | 15/20 (75%) |
| JUDGE | 29 (26 yes, 3 no) |
| SKIP (score <0.8) | 11 |
| NO_MASK | 0 |
| colour-rejected | 0 |

Rejects:

- 8/10 0826 rejects and 3/5 0902 rejects are SKIP with scores 0.555-0.785
  (mostly correct targets below the 0.8 gate).
- One 0826 reject is JUDGE yes but `p_yes=0.748` (just below threshold).
- Three 0902/0826 rejects are Qwen no (`p_yes` 0.049 / 0.317 / 0.433).

Visual spot-check (6 accepted, 2 rejected):

- Accepted: 0826 ep84/102/122, 0902 ep55/90/218 — all masks cover the clear
  BE WTR bottle; no colored neighbour accepted.
- Rejected: 0826 ep81 score 0.77 (correct target, gate), 0902 ep22 score 0.883
  but Qwen no (conservative; the clear bottle has a Coke behind it).
- No wrong-object accepted in the sample.

## 4. Verdict

The target-aware advisor is **promising**: 62.5% coverage, zero colour
rejections, and the sampled accepted masks are the clear BE WTR bottle. The
false negatives are mostly conservative (low score or Qwen no), not wrong
objects. This is a real improvement over E08's generic `bottle`.

It is **not yet a validated labeler**:

- Only 40 frames, one frame per episode; no human IoU.
- Precision is estimated from 6 accepted samples, not measured.
- The 0.8 gate drops many correct targets (scores 0.7-0.79).

## 5. Next

1. Lower the gate to 0.7 and/or add a `clear glass bottle` fallback; rerun the
   rejected frames and compare Qwen judgments.
2. Expand accepted episodes to all 8 frames per episode and manually audit
   20-30 masks; estimate precision.
3. If precision >= 80%, use the accepted masks/boxes as BE WTR labels for E07
   detector retraining (the current E07 BE WTR recall is 0.00/0.16).
4. Otherwise, manual/semi-manual BE WTR boxes.

## 6. Limits

- One frame per episode; even spacing, not a random sample.
- Qwen `p_yes` is still a proxy; the SKU-specific query helps but is not a
  human label.
- No ground-truth masks; precision is a spot-check estimate.
- The Orin service was stopped after the batch; no persistent service.
