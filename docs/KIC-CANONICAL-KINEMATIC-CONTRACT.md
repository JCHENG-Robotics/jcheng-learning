# KIC canonical kinematic contract (candidate v1)

Status: **repository-local candidate**, 2026-12-08. This is not a published
cross-repository interface until `jcheng-interfaces` review and versioning.
It exists to prevent raw recorder values, normalized values, model values and
physical calibration values from being conflated.

Implementation:

- `src/jcheng_learning/kinematics/contract.py`
- `src/jcheng_learning/schemas/kinematic-state.v1.schema.json`
- `tests/test_kinematic_contract.py`
- golden fixture `tests/fixtures/kic/piper_x_state.json`

## 1. Canonical joint state

Required fields:

| Field | Semantics |
|---|---|
| `schema` | `jcheng.kinematic.state.v1` |
| `sequence`, `timestamp_ns` | non-negative sample identity and time |
| `clock_domain` | explicit clock; per-episode relative clocks stay labelled |
| `frame_id` | frame in which the state is expressed |
| `joint_names` | ordered, unique names |
| `positions` | rad for revolute/continuous, m for prismatic |
| `velocities` | rad/s or m/s according to joint type |
| `units`, `joint_types` | explicit, checked against the type |
| `signs`, `zero_offsets`, optional `raw_scales` | ±1, finite SI offsets, and positive per-joint scales |
| `limits` | one or more named limit layers |
| `calibration_id`, `calibration_revision` | required provenance |
| `model_id`, `model_revision` | required model provenance |
| `source`, `provenance` | required lineage |
| `valid` | explicit validity flag; no silent clipping |

Raw-to-canonical equation:

`q_canonical = sign * raw_scale * q_raw + zero_offset`

Omitting `raw_scales` means the input is already in the declared SI units.
`raw_from_canonical` inverts the equation within the declared recorder domain.
The map preserves invertibility without applying recorder clipping.
Each limit layer must use the corresponding state units.

## 2. Joint limit layers

Layers are separate and not forced to be equal:

1. manufacturer documented;
2. firmware;
3. recorder calibration;
4. URDF/model;
5. simulator;
6. software operational;
7. physically verified (may be UNKNOWN).

Every layer carries `name`, `source`, `revision`, `status`, and per-joint
lower/upper values. A state may be valid in firmware but outside the narrower
URDF layer; that is reported, not hidden. The J4 −5° model-limit-fitting offset
from G1 is **not** part of the contract.

PiPER X G1 evidence remains the source for the current URDF/firmware values;
this contract does not promote either layer to physical truth.

## 3. Gripper contract

The following are distinct quantities and must not share a field:

- normalized gripper command;
- physical finger displacement;
- individual finger joint position;
- model opening;
- physical jaw gap;
- motor position;
- gripping force;
- contact state.

The PiPER X model uses `model_gap = master command` with a zero closed gap.
The physical closed-gap claim (25.4 mm) is UNVERIFIED, and the 103.08 mm caliper
observation is AMBIGUOUS. The `1127-20` gripper direction is inverted relative
to own-real and is dataset-specific.

## 4. Frames and TCP

Frames are explicit: `base_link`, joint frames, `link6`, `flange_link`,
`gripper_base`, `gripper_link1/2`, tool/TCP and grasp reference. Every FK
result must name the frame it computes.

The current TCP candidates are 0.1425, 0.1500 and 0.1065 m plus a pad-centroid
definition. None is physical truth. Orientation-only observations cannot
distinguish them; position-only observations need uncertainty below the
pairwise separation (0.75–4.35 cm for the listed candidates).

The frame transform convention is REP-103 fixed-axis RPY,
`T_parent_child`, right-handed, metres/radians. `FrameTransform.matrix()` is
validated as a rigid transform in tests.

## 5. Validation and compatibility

The contract has:

- JSON Schema validation;
- a golden PiPER X fixture;
- round-trip `to_dict`/`from_dict` equality;
- invalid-input rejection (duplicate names, wrong units, bad sign, NaN,
  missing calibration, wrong schema);
- explicit schema version (v1 only);
- raw/canonical inverse tests.

A future v2 must add a migration and keep v1 readable; a renamed or reordered
joint must not be accepted silently.

## 6. Promotion path

1. KIC uses this candidate locally for calibration/observability experiments.
2. A proposal is opened in `jcheng-interfaces` with the schema and the G1/G1.1
   evidence.
3. The cross-repo contract is versioned/tagged only after review; no product
   repository is changed before that.
4. Until then, the system `robot-profile.v2` and interfaces IDL remain the
   runtime authorities for deployed code.
