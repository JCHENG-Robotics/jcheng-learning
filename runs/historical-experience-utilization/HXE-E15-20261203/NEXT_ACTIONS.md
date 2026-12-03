# Next actions — HXE-E15-20261203

## P0

1. **Adopt top-K + centre-IoU selection** for the bottle proposal. Top-1 is not
   safe; DINO-only selection is also unsafe. The centre/gripper prior selects the
   grasped target.
2. **Keep centre50 as the fallback** when no candidate has a centre-IoU > 0.

## P1

1. **Qwen-verify the selected crop**, especially BE WTR (0.80/0.55). Use a
   SKU-specific judge query and reject low-confidence matches.
2. **BE WTR fallback prompt** (`transparent glass bottle`) when DINO confidence
   is low; E09/E10 reached 85% coverage with that prompt.
3. **Evaluate on the full 0902/0826 sets** (all frames, not 20 episodes/class)
   before any deployment claim.

## P2

1. **DINOv3** when the gated request is approved.
2. **Third session** and **closed-loop action** remain as before.

## Do not

- Do not use top-1 `bottle` as the target.
- Do not use DINO-only candidate selection; it picks confidently wrong bottles.
- Do not claim BE WTR is solved; it is still 0.55 on 0902.
- Do not commit raw frames, crops, masks or weights.
