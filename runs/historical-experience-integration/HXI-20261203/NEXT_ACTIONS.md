# Next actions — HXI-20261203

## P0
1. Review/merge system PR #139 (F5-05 terminal semantics) and rerun the system gate.
2. Review/merge Ops PR #28 (review + debt candidates); assign TD ids.
3. Review/merge Learning PR (experience pipeline + run evidence).

## P1
1. Run ACT to a real loss plateau on 0826-200 ep 0–179, then evaluate on
   180–199 and 0902; the current extended run is budget-limited, not converged.
2. The residual TCN only shows a teacher-forced h32 win (0.0986 vs CV 0.1146);
   it loses at h8/h16 and its autoregressive rollout is worse. Do not scale the
   model without a closed-loop protocol.
3. Measure AR5 signs/zeros/unit and the cell/tool frame before any retarget claim.

## P2
1. Add a Benchmark suite for the JCR-MMR-002 regression corpus after the protocol is
   frozen; do not import the raw data.
2. Add a collision model and joint-wrap-aware continuous IK.
3. Define frame idempotency/ordering in jcheng-interfaces.

## Do not
- Do not replay raw 25 Hz teleop without resampling.
- Do not describe position-only sub-mm as pose/SE(3) transfer.
- Do not register candidate primitives as production skills.
- Do not upload data or weights; do not command a real robot.
