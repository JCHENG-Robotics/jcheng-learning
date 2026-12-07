# JCR-MMR-002 policy I/O adapters

`jcheng_learning.lerobot.jcr_mmr_002_policy` maps the live JCR-MMR-002 policy boundary without
importing torch, lerobot or a device driver. It is a port of B3 `lerobot-jcr-mmr-002`
`robots/jcr-mmr-002/policy_adapter.py` with the `lerobot.inference` types replaced by
plain dataclasses, and vectors default to the **ecosystem order** `L7, LG, R7,
RG` (see `docs/JCR-MMR-002-ACTION-ORDER.md`).

| function | direction | result |
|---|---|---|
| `policy_features(camera_streams=...)` | serving feature description | `(features, action_feature)` |
| `bridge_state_vector(state, order=...)` | bridge `jcr-mmr-002.vla.observation` → 16-D | `np.float32[16]` |
| `observation_from_frame(state, images, task, capture_time)` | one aligned frame → policy observation | `PolicyObservation` |
| `action_chunk_from_canonical(chunk, ...)` | policy chunk → cross-layer chunk | `ercs.crosslayer.action_chunk.v1` dict |

## Features

```python
features, action = policy_features(("front", "wrist_left", "wrist_right"))
# observation.state: float32[16], names = ecosystem order
# observation.images.<role>: uint8 (480, 640, 3)
# action: float32[16], names = ecosystem order
```

State/action field tuples must be exactly the B3 or ecosystem order; a mixed or
short tuple raises instead of silently reindexing. B3 checkpoints keep
`B3_ACTION_FIELDS`.

## Bridge state

```python
vector = bridge_state_vector(state)             # ecosystem order, float32[16]
vector_b3 = bridge_state_vector(state, order="b3")
```

The bridge payload must carry `left_arm.position`/`right_arm.position` (7 each)
and `*_gripper.opening`; non-finite values and short arms are rejected. Gripper
openings are not clipped here — clipping belongs to the action projection.

## Action chunk

```python
chunk = action_chunk_from_canonical(
    actions,                       # (steps, 16) or (1, steps, 16)
    action_interval_s=0.04,
    observation_id=obs_id,
    sequence_id=seq,
    policy={"policy_id": ..., "checkpoint": ..., "processor_version": ...},
)
```

`dual_arm_joint_position` is always left joints 1–7 then right joints 1–7,
whether the input columns were B3 or ecosystem order; gripper openings are
clipped to `[0, 1]`. The bridge/Core still owns admission, deadline and units
(`client_id`, `lease_id`, `action_domain`, `units` are passed through when
given). The module never starts a policy or admits an action.

## Checkpoint loader (optional `lerobot` extra)

`jcheng_learning.inference.jcr_mmr_002_loader.load_jcr_mmr_002_policy_runner(checkpoint, ...)`
is the runtime half of the validator. It imports lerobot lazily, so base
installs and CI never load torch:

1. `validate_jcr_mmr_002_checkpoint` checks the normalizer dimensions and B3 action
   order **before** any model is constructed;
2. only the in-memory `config.input_features`/`output_features` shapes are
   corrected when the exported metadata disagrees with the normalizer;
3. the policy, pre/post-processors and `lerobot.inference.PolicyRunner` are
   built with **B3-order** state/action features (`L7, R7, LG, RG`), because
   that is the checkpoint's training order; the action feature keeps the
   checkpoint's **raw** names (for example `teleop_arm.left_arm_joint_1`),
   because `PolicyRunner` compares them verbatim with
   `config.action_feature_names`;
4. the checkpoint files are never rewritten.

```python
from jcheng_learning.inference.jcr_mmr_002_loader import load_jcr_mmr_002_policy_runner

runner, config = load_jcr_mmr_002_policy_runner(
    "/opt/jcheng/models/jcr-mmr-002-pi05",
    device="cpu",
    camera_streams=("front", "wrist_left", "wrist_right"),
    action_interval_s=0.04,
)
```

The runner exposes B3-order columns with the checkpoint's raw names. Use
`ecosystem_to_b3` (or pass `B3_ACTION_FIELDS` to `action_chunk_from_canonical`)
at the bridge boundary.
The loader needs the pinned lerobot 0.7.1 extra; without it the import fails at
call time, not at package import. Model construction itself is not exercised by
the unit tests (they monkeypatch the lerobot classes); the metadata path is
covered by `tests/test_jcr_mmr_002_checkpoint.py`.
