# Cross-embodiment report — HXM-E04

> Model-based only. JCR-MMR-002 joint signs/zeros, the AR5 identity and the cell frame
> are unverified. No real robot was commanded. The 180°/90° base transform is a
> hypothesis fitted on one episode, not a calibration.

## 1. What changed from HXM-20261202

Phase 6 solved **position-only** IK and reported sub-millimetre tracking after a
180° base-yaw alignment. E04 adds the missing orientation dimension. The result
is materially different: position remains excellent, **orientation does not
transfer**.

## 2. SE(3) pose retargeting

Target: AR5R TCP pose from the recorded joints, transformed into the PiPER base
frame by a yaw hypothesis selected on one calibration episode. Solver: damped
least squares over 6-DOF PiPER joints with a continuity regulariser, bounds from
the system PiPER profile. Held-out episodes 1–6.

| metric | result |
|---|---|
| calibration position error | 0.72 mm |
| held-out median position error | **0.77 mm** |
| held-out median orientation error | **13.3°** (p95 24.0°) |
| frames meeting <5 mm and <2° | **0.8%** |
| velocity-limit violation frames | 7 |
| max joint step | 2.88 rad (joint-limit/wrap jump) |

The position channel is nearly exact, but the orientation channel fails: a
6-DoF arm cannot match both the position and the 97°-median orientation variation
of the task without a correct tool/end-effector frame and a continuous solution.
The 2.88 rad jumps are a solver-continuity defect, not a hardware result.

## 3. Orientation matters

Right-arm TCP orientation variation over one task episode:

| metric | value |
|---|---|
| median variation from first frame | **97.1°** |
| p95 | 99.5° |
| max | 105.3° |

A position-only retarget therefore discards most of the task's orientation
content. The earlier "sub-millimetre" result must be read as position-only.

## 4. Base transform is not stable across objectives

| objective | selected transform | position error | orientation error |
|---|---|---|---|
| position-only (HXM-20261202) | 180° yaw | ~0.03 mm | not evaluated |
| SE(3) pose (E04) | 90° yaw | 0.77 mm | 13.3° |

The transform is being selected by the objective, which is evidence that it is
not a measured calibration. It must remain a **hypothesis**.

## 5. Bimanual relative pose

From AR5L/AR5R model FK over 20 episodes (1,238 samples):

| metric | value |
|---|---|
| left-right TCP distance median / p95 | 0.731 m / 1.351 m |
| relative orientation median / p95 | 178.1° / 179.8° |

The arms are mounted roughly opposed; a single-arm PiPER cannot reproduce the
dual-arm relative pose. Left/right relative pose is a model fact, not a measured
cell transform.

## 6. Workspace, velocity and collision

- Pose-IK coverage (position + orientation): **0.8%** of frames meet 5 mm/2°.
- Velocity: 7 held-out frames exceed the PiPER profile's 1.5 rad/s at the 0.2 s
  sample spacing; the solver needs joint-wrap-aware continuity before any
  runtime claim.
- Collision: **BLOCKED**. URDF collision meshes exist, but no verified collision
  checker was loaded and no sphere proxy is claimed. Self-collision and
  environment collision were not evaluated.

## 7. Single-arm subskills

Right-arm candidate primitives can be mapped to PiPER X in a position-only,
model-based sense; left-arm primitives map to AR5L; both-arm primitives are
dual-arm only. Full mapping: `data/cross_embodiment_se3.json`.

## 8. Verdict

| item | status |
|---|---|
| position-only relative retarget | **PROMISING** (model-only) |
| SE(3) pose retarget | **REJECTED** at the current solver/frame quality (0.8% success) |
| absolute pose / calibrated transfer | **BLOCKED** |
| collision feasibility | **BLOCKED** |
| single-arm subskill mapping | **INCUBATE** |

Required before any upgrade: measured AR5 signs/zeros, a measured cell and tool
frame, a continuous joint-wrap-aware IK, and a verified collision model.

Artifacts: `cross_embodiment_se3.json`,
`figures/transfer/se3_position_error.png`, `se3_orientation_error.png`.
