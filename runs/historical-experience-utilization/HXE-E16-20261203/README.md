# HXE-E16-20261203 — Qwen verification of selected crops

Offline only. No robot motion, no DDS, no device access.

## Result in one line

Qwen verification is a useful **abstention gate**: accepted accuracy 94.0%
(0826) / 83.3% (0902) at 83%/80% coverage, but it does not improve BE WTR and
adds almost no macro-F1 (0.915 -> 0.931; 0.837 -> 0.836).

## Start here

- [HXE_E16_REPORT.md](HXE_E16_REPORT.md)
- [data/qwen_verify.json](data/qwen_verify.json)
- [scripts/qwen_judge_server.py](scripts/qwen_judge_server.py)
- [scripts/hxe_e16_qwen_verify.py](scripts/hxe_e16_qwen_verify.py)

## Numbers

| session | baseline | qwen top2 | coverage | accepted accuracy |
|---|---:|---:|---:|---:|
| 0826 | 0.915 | 0.931 | 83.3% | 94.0% |
| 0902 | 0.837 | 0.836 | 80.0% | 83.3% |

BE WTR is unchanged: 0.80 / 0.55. Qwen only corrected 1-2 top1 errors per
session; mostly it rejected frames.

## Next

1. Use Qwen as an `unknown` gate for operator review, not as a classifier.
2. BE WTR-specific fallback prompt (`transparent glass bottle`) when Qwen
   rejects both top candidates.
3. DINOv3 when the gated request is approved.

## Boundary

60 frames/session, last frame, max two Qwen queries, p_yes 0.8. Raw frames/crops
stay outside the repo.
