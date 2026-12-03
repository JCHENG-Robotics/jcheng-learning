# HXE-E09-20261203 — target-aware BE WTR labeling batch

Offline probe only. No robot motion, no DDS, no device access. The Orin
services were stopped after the batch.

## Result in one line

A target-aware advisor (`sam_prompt="transparent glass bottle"`, SKU-specific
Qwen judge, green/red mask filter) accepted **25/40 BE WTR frames (62.5%)**;
sampled accepted masks are the clear bottle, and the false negatives are mostly
conservative (low score/Qwen no), not wrong objects.

## Start here

- [HXE_E09_REPORT.md](HXE_E09_REPORT.md)
- [data/be_wtr_batch.json](data/be_wtr_batch.json)
- [scripts/sam3_advisor_target.py](scripts/sam3_advisor_target.py)
- [scripts/hxe_e09_be_wtr_batch.py](scripts/hxe_e09_be_wtr_batch.py)

## Batch numbers

| item | value |
|---|---:|
| total | 40 |
| accepted | 25 (62.5%) |
| 0826 coverage | 10/20 (50%) |
| 0902 coverage | 15/20 (75%) |
| JUDGE | 29 (26 yes, 3 no) |
| SKIP | 11 |
| NO_MASK | 0 |
| colour-rejected | 0 |

The 0.8 SAM3 gate drops many correct targets (scores 0.70-0.79). A lower gate
and a `clear glass bottle` fallback are the next tuning step.

## Boundary

One frame per episode, 40 frames total; no human IoU; precision is a 6-sample
spot check. Qwen `p_yes` is a proxy, not a human label. The Orin service was
stopped. Raw frames/overlays stay outside the repository.
