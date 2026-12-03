# HXE-E11 — 8-frame BE WTR expansion and detector retrain (result)

> Offline only. No robot motion, no DDS, no device access. The Orin services
> were stopped after the run. The earlier `HXE_E11_STATUS.md` records the first
> failed attempt (SSH tunnel, 100/200 frames); this file records the successful
> retry with per-frame checkpointing.

## 1. Expansion

- 25 accepted 0826 BE WTR episodes from E10, all 8 frames each -> 200 frames.
- Target-aware advisor: gate 0.7, `transparent glass bottle` then
  `clear glass bottle` fallback, SKU-specific Qwen judge, green/red <=0.05.
- Per-frame JSONL checkpointing; no data lost.

| item | value |
|---|---:|
| total frames | 200 |
| accepted | **140 (70%)** |
| episodes with accepted frames | 25/25 |
| accepted per episode | 2-8 |
| transparent prompt accepted | 132 |
| clear fallback accepted | 8 |

## 2. Detector retrain (forward)

Replace the central BE WTR box with the SAM3 bbox on the 140 accepted 0826
frames; the other 0826 BE WTR frames keep the central box. Retrain YOLOv8n
(40 epochs), evaluate 0902.

| forward 0826 -> 0902 | central (E07) | 25 SAM3 (E10) | 140 SAM3 (E11) |
|---|---:|---:|---:|
| episode macro-F1 | 0.522 | 0.671 | **0.611** |
| BE WTR episode recall | 0.000 | 0.190 | **0.214** |
| Coca-Cola episode recall | 0.952 | 1.000 | **0.762** |
| Sprite episode recall | 1.000 | 1.000 | 1.000 |

More SAM3 BE WTR boxes moved BE WTR slightly (0.19 -> 0.21) but **degraded Coke**
(1.00 -> 0.76), so overall fell (0.671 -> 0.611). The target BE WTR recall >=0.5
was not reached; centre50 remains 0.890.

## 3. Why it did not work

- The SAM3 BE WTR boxes are **noisy**: the target is a transparent bottle, and
  the box/mask often includes the Coke/Sprite visible through or behind it.
  Training on those boxes teaches the detector to confuse BE WTR with Coke.
- The accepted set is still only 70% of frames and biased to the frames where
  SAM3 happened to isolate the clear bottle.
- A detector trained on pseudo-boxes cannot recover the transparent-bottle
  appearance; it is a label-quality limit, not a model-size limit.

## 4. Verdict

**Stop the SAM3-pseudo-label detector expansion.** It does not reach the BE WTR
target and it hurts Coke. The target-aware advisor is still useful as a
**candidate-labeling/annotation tool** (E09/E10), but not as a detector training
source at this quality.

Current best identity input remains **centre50 + target-visibility gate + 1-5
shot calibration** (forward 0.890, reverse 0.984, 1-shot 0.997, 5-shot 1.000).

If a detector is still required:

1. **Manual/semi-manual clean BE WTR boxes** that exclude the colored background
   (or a segmentation mask with background suppression).
2. **Hybrid**: detector for Coca-Cola/Sprite + centre50 for BE WTR; but E11's
   Coke degradation means this needs a fresh evaluation, not an assumption.
3. A **third session** to separate class and session effects.

## 5. Limits

- Only forward retrained; reverse not retrained.
- 140 SAM3 boxes, no random precision audit of the expansion set (E10 audited
  20/20 accepted frames; E11 did not repeat the audit).
- Transparent-bottle boxes include background products; no human IoU.
- No robot, no closed-loop success, no production claim.
