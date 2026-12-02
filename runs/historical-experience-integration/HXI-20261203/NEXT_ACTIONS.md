# Next actions — HXI-20261203

## P0
1. Review/merge system PR #139 (F5-05 terminal semantics) and rerun the system gate.
2. Review/merge Ops PR #28 (review + debt candidates); assign TD ids.
3. Review/merge Learning PR (experience pipeline + run evidence).

## P1
1. Run a converged ACT experiment (loss plateau, not a fixed step count) on the
   full 0826-200 session, then evaluate on 180–199 and 0902.
2. Try a constrained residual/SE(3) action model only if it beats CV at h8 with
   the same split; otherwise stop.
3. Measure AR5 signs/zeros/unit and the cell/tool frame before any retarget claim.

## P2
1. Add a Benchmark suite for the K27 regression corpus after the protocol is
   frozen; do not import the raw data.
2. Add a collision model and joint-wrap-aware continuous IK.
3. Define frame idempotency/ordering in jcheng-interfaces.

## Do not
- Do not replay raw 25 Hz teleop without resampling.
- Do not describe position-only sub-mm as pose/SE(3) transfer.
- Do not register candidate primitives as production skills.
- Do not upload data or weights; do not command a real robot.
