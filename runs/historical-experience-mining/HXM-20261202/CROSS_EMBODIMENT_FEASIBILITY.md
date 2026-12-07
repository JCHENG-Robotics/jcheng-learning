# Cross-embodiment transfer feasibility

> JCR-MMR-002 is recorded as a dual 7-DoF arm platform and the learning profile names it
> "JCR-MMR-002 dual AR5". The official AR5L/AR5R URDFs and the PiPER X URDF are parsed
> locally. **No joint sign, zero offset or cell calibration is verified.** Every
> pose here is a URDF model pose; this is not a calibrated transfer and no robot
> was commanded.

## 1. Identity status

- 7 joints per arm, 16-D state/action with two normalised grippers.
- All observed actions lie inside the official AR5 joint envelopes.
- The physical unit, serial, signs and zero offsets are **unverified**; the
  AR5 identity is model-consistent only. Do not plan or deploy from it.

## 2. Model workspace

| frame | min (m) | max (m) | span (m) |
|---|---|---|---|
| AR5L (JCR-MMR-002 left) | [-0.2127, 0.215, -0.1353] | [0.5878, 0.6832, 0.5158] | [0.8006, 0.4682, 0.6511] |
| AR5R (JCR-MMR-002 right) | [-0.1309, -0.6833, -0.2041] | [0.5833, -0.1747, 0.4939] | [0.7141, 0.5086, 0.6979] |
| PiPER X uniform | [-0.6287, -0.657, -0.2848] | [0.6525, 0.6545, 0.7898] | [1.2812, 1.3115, 1.0746] |

**87.9%** of the AR5R model
TCP points fall inside the axis-aligned PiPER model workspace. The arms are
kinematically compatible in reach; the frames are not aligned.

## 3. Joint-space compatibility (right arm -> PiPER X, raw)

| joint | frames outside PiPER limits | velocity above 1.5 rad/s |
|---|---|---|
| j1 | 0.0% | 0.1% |
| j2 | 0.0% | 0.1% |
| j3 | **100.0%** | 0.1% |
| j4 | **40.4%** | 1.3% |
| j5 | 0.0% | 0.1% |
| j6 | 0.0% | 0.2% |

The j3 sign is inverted between the JCR-MMR-002 export and the PiPER profile (100%
outside); j4 is 40% outside. **Raw joint mapping is rejected.** A sign/zero
calibration is mandatory. The velocity excess is small (1.4% of frames) but
non-zero.

The JCR-MMR-002 7th joint carries **7.1%** of the
right-arm path length with std 0.280 rad; a 6-DoF PiPER
cannot reproduce it.

## 4. Relative-motion IK retargeting

Naive identity-frame model-to-model IK: median position error
**0.2370 m**, only
9.4% of frames under 5 mm. The targets are
reachable but the base frames disagree.

Refinement experiment (`phase6b`): search 8 axis-aligned yaw/flip transforms on
one calibration episode, evaluate on 6 held-out episodes. Best transform:
**yaw180_flipy** (a 180-degree base yaw). Median error
**0.000027 m**, 100% of held-out frames <5 mm. Identity
frame on the same held-out episodes: 0.2304 m.

This proves the failure was a **frame convention**, not reach. It does **not**
prove a calibrated transfer: the transform was fitted on one episode, orientation
is not constrained, and the JCR-MMR-002 signs/zeros are unverified.

## 5. Candidate skill mapping

The 24 candidate primitives are native to JCR-MMR-002/AR5. Right-arm primitives are
`candidate` for PiPER X (6-DoF, position-only, j7 dropped); left-arm and
both-arm primitives are not direct. Full table:
`data/cross_embodiment.json` (`candidate_skill_mapping`).

## 6. Blockers

1. JCR-MMR-002 joint sign/zero offsets and the AR5 identity are unverified.
2. No cell calibration for either arm pair.
3. PiPER X is 6-DoF; orientation and j7 redundancy are lost.
4. Gripper is normalised 0..1 with no metric stroke in JCR-MMR-002, metric in PiPER.
5. No real-robot authorization for any transfer (offline only).

Figures: `figures/transfer/workspace_comparison.png`,
`joint_limit_mismatch.png`, `ik_error.png`, `bimanual_and_j7.png`,
`frame_search.png`.
