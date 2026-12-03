# HXE-E11-20261203 — BE WTR expansion and retrain

Status: **completed; negative for the pseudo-label detector.** No robot motion,
no DDS, no device access.

## Result in one line

Expanding SAM3 BE WTR labels to 8 frames/episode (140/200 accepted, 70%) moved
BE WTR recall only 0.19 -> 0.21 and **degraded Coke 1.00 -> 0.76**; forward
episode macro-F1 fell 0.671 -> 0.611, still far below centre50 0.890. Stop the
pseudo-label detector expansion.

## Start here

- [HXE_E11_RESULT.md](HXE_E11_RESULT.md)
- [HXE_E11_STATUS.md](HXE_E11_STATUS.md) — first failed attempt (SSH tunnel)
- [data/be_wtr_expand_0826.json](data/be_wtr_expand_0826.json)
- [data/detector_retrain_140.json](data/detector_retrain_140.json)

## Numbers

| forward 0826 -> 0902 | central E07 | 25 SAM3 E10 | 140 SAM3 E11 |
|---|---:|---:|---:|
| episode macro-F1 | 0.522 | 0.671 | 0.611 |
| BE WTR recall | 0.000 | 0.190 | 0.214 |
| Coca-Cola recall | 0.952 | 1.000 | 0.762 |
| Sprite recall | 1.000 | 1.000 | 1.000 |

## Boundary

The expansion accepted 140/200 frames; the transparent-bottle boxes include
background products, which is why Coke degrades. No random precision audit of
the 140 labels; no human IoU. Centre50 remains the identity baseline. Raw
frames/overlays/datasets/weights stay outside the repository.
