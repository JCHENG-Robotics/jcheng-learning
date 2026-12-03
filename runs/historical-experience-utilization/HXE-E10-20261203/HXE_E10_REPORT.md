# HXE-E10 — gate 0.7 + fallback, audit, and detector retrain

> Offline only. No robot motion, no DDS, no device access. The Orin services were
> stopped after the batch and retrain.

## 1. Batch

- Modified advisor from E09 (separate `sam_prompt` / `judge_query`, mask colour
  ratios), started with **gate 0.7**.
- Prompts tried per frame: `transparent glass bottle`, then `clear glass bottle`
  as fallback.
- 30 BE WTR episodes per session (0826, 0902), last frame each -> 60 frames.
- Accept: `gate=JUDGE`, Qwen yes, `p_yes >= 0.8`, green/red <= 0.05.

## 2. Coverage

| item | value |
|---|---:|
| total | 60 |
| accepted | **51 (85%)** |
| 0826 | 25/30 (83%) |
| 0902 | 26/30 (87%) |
| chosen `transparent glass bottle` | 57 (48 accepted) |
| chosen `clear glass bottle` fallback | 3 (3 accepted) |
| JUDGE yes / no | 51 / 3 |
| SKIP / NO_MASK | 5 / 1 |

The 0.7 gate plus the clear-glass fallback raises coverage from 62.5% (E09,
gate 0.8, no fallback) to **85%**.

## 3. Manual audit

- Agent visual audit of the first 10 accepted overlays per session (20 total):
  **20/20 are the clear BE WTR bottle**; no wrong-object accept.
- Some accepted clear bottles have a Coke/Sprite visible *through* the
  transparent bottle; the mask colour ratios are still <=0.05.
- The 8 rejected overlays are mostly correct targets conservatively rejected by
  low score or Qwen no (the clear bottle with a coloured product behind it).
- This is a sample audit, not a random precision measurement.

## 4. Detector retrain (forward)

Replace the central-box BE WTR label with the SAM3 bbox for the 25 accepted
0826 frames; the other 0826 BE WTR frames keep the central box. Retrain the
YOLOv8n 3-class detector (40 epochs) and evaluate on 0902.

| metric (forward 0826 -> 0902) | E07 central box | E10 SAM3 labels |
|---|---:|---:|
| episode macro-F1 | 0.522 | **0.671** |
| BE WTR episode recall | 0.000 | **0.190** |
| Coca-Cola episode recall | 0.952 | 1.000 |
| Sprite episode recall | 1.000 | 1.000 |

Direction is positive, but 25 SAM3 BE WTR frames are not enough: BE WTR recall
is still 0.19 and overall 0.671 is below the centre50 reference (0.890).

## 5. Verdict

- **The target-aware advisor is now usable as a BE WTR candidate labeler**
  (85% coverage; 20/20 sampled accepted masks correct). It is not a validated
  precision number yet.
- **SAM3 BE WTR boxes help the detector directionally** (BE WTR 0.00 -> 0.19;
  overall 0.522 -> 0.671), but 25 frames are insufficient.
- The next decisive test is to **expand SAM3 BE WTR labels to all 8 frames of the
  accepted episodes** (about 200 frames for 0826) or to more episodes, then
  retrain. If BE WTR recall >=0.5 and overall approaches centre50, the detector
  becomes viable; otherwise use the hybrid (detector for Coke/Sprite, centre50
  for BE WTR) or manual boxes.

## 6. Limits

- 20/20 audit is the first 10 accepted per session, not a random sample.
- Qwen `p_yes` is a proxy; no human IoU.
- Only forward retrained; reverse is not retrained.
- 25 SAM3 labels among 400 BE WTR training frames; the rest still use the
  central box.
- No robot, no closed-loop success, no production claim.
