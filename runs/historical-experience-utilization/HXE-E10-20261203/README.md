# HXE-E10-20261203 — gate 0.7 + fallback, audit, detector retrain

Offline only. No robot motion, no DDS, no device access. The Orin services were
stopped after the batch and retrain.

## Result in one line

Gate 0.7 + `clear glass bottle` fallback raises BE WTR coverage to **51/60
(85%)**; the 20 accepted masks audited are all the clear bottle. Replacing the
central box with 25 SAM3 BE WTR boxes improves the forward detector from
**0.522 to 0.671** episode macro-F1 (BE WTR recall 0.00 -> 0.19) — direction is
right, but 25 labels are not enough.

## Start here

- [HXE_E10_REPORT.md](HXE_E10_REPORT.md)
- [data/be_wtr_batch.json](data/be_wtr_batch.json)
- [data/audit.json](data/audit.json)
- [data/detector_retrain.json](data/detector_retrain.json)

## Numbers

| item | value |
|---|---:|
| accepted / total | 51/60 (85%) |
| 0826 / 0902 coverage | 25/30 (83%) / 26/30 (87%) |
| fallback chosen | 3/60 |
| audit | 20/20 accepted are clear BE WTR; no wrong-object accept |
| forward detector macro-F1 | 0.522 -> **0.671** |
| forward BE WTR recall | 0.00 -> **0.19** |

## Next

Expand SAM3 BE WTR labels to all 8 frames of the accepted episodes (~200 frames
for 0826), retrain, and check BE WTR recall >=0.5 / overall near centre50. If it
does not get there, use the hybrid (detector for Coke/Sprite, centre50 for
BE WTR) or manual boxes.

## Boundary

The 20/20 audit is the first 10 accepted per session, not a random sample.
Qwen `p_yes` is a proxy; no human IoU. Only forward is retrained. The Orin
services were stopped. Raw frames/overlays stay outside the repository.
