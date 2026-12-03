# HXE-E08-20261203 — Qwen + SAM3 advisory probe

Offline probe only. No robot motion, no DDS, no device access. The Orin
services were stopped after the probe.

## Result in one line

Qwen3-VL-8B + SAM3 is clean for Coca-Cola/Sprite (SAM3 0.89-0.97, Qwen yes), but
**not yet a reliable BE WTR labeler**: `transparent glass bottle` works on only
2/4 probed BE WTR frames, and `bottle` can mask the wrong bottle while Qwen
still says yes because its judge is category-level, not SKU-level.

## Start here

- [HXE_E08_REPORT.md](HXE_E08_REPORT.md)
- [data/probe.json](data/probe.json)
- [data/prompt_variants.json](data/prompt_variants.json)
- [scripts/hxe_e08_qwen_sam3_probe.py](scripts/hxe_e08_qwen_sam3_probe.py)

## Key findings

| class | probe result |
|---|---|
| Coca-Cola / Sprite | SAM3 0.89-0.97, Qwen yes; boxes sensible |
| BE WTR | `water bottle`/`clear plastic bottle` mostly NO_MASK/SKIP/Qwen-no; `transparent glass bottle` 2/4 success; `bottle` unsafe |
| 0818 ep2 | Coca-Cola prompt 0.695 SKIP; foreground Sprite not accepted, target Coke not recovered |

The wrong-bottle case: 0902 ep0 with prompt `bottle` masks the left **Sprite**,
not the clear BE WTR; Qwen says yes (p_yes 0.947) because it validates "is this
a bottle?", not "is this the BE WTR target?".

## What would make it usable

1. Separate SAM prompt (`transparent glass bottle`) from the Qwen judge query
   ("Is this the BE WTR transparent bottle with a white label, not a Sprite or
   Coke?").
2. Multi-mask candidates; Qwen selects the target; reject green/red-dominated
   masks.
3. BE WTR batch (e.g., 20 episodes/class) with manual spot-check; if precision
   ≥80%, use the accepted masks/boxes as BE WTR labels for E07 retraining.
4. Otherwise, manual/semi-manual BE WTR boxes.

## Boundary

17 + 21 requests on a handful of frames; no ground-truth masks; Qwen p_yes is a
category-level proxy. The advisor was stopped after the probe. No robot, DDS or
production claim. Raw frames/overlays and the service stay outside the
repository.
