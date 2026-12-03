# HXE-E17-20261203 — BE WTR fallback on unknown frames

Offline only. No robot motion, no DDS, no device access.

## Result in one line

BE WTR prompt fallback accepts only 2/10 (0826) and 3/12 (0902) unknown frames;
0902 macro-F1 moves 0.836 -> 0.840 and one Sprite is falsely accepted as BE WTR.
This is diminishing returns, not a fix.

## Start here

- [HXE_E17_REPORT.md](HXE_E17_REPORT.md)
- [Program summary E02–E17](../PROGRAM_SUMMARY-20261203.md)
- [data/be_wtr_fallback.json](data/be_wtr_fallback.json)
- [scripts/hxe_e17_be_wtr_fallback.py](scripts/hxe_e17_be_wtr_fallback.py)

## Numbers

| session | unknown | accepted | baseline | fallback | BE WTR recall |
|---|---:|---:|---:|---:|---:|
| 0826 | 10 | 2 | 0.931 | 0.931 | 0.80 -> 0.80 |
| 0902 | 12 | 3 | 0.836 | 0.840 | 0.55 -> 0.60 |

Most remaining unknowns are NO_MASK/SKIP; the clear-glass prompt cannot find the
bottle, and one Sprite passes the BE WTR judge.

## Next

1. Stop prompt engineering for BE WTR; use `unknown` + operator review.
2. Collect a third session or manual BE WTR labels if the class must be solved.
3. DINOv3 only if the gated request is approved; it is not a guaranteed fix.

## Boundary

22 unknown frames, one prompt, one threshold. No robot or production claim.
