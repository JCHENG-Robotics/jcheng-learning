# K27 policy I/O adapters

`jcheng_learning.lerobot.k27_policy` maps the live K27 policy boundary without
importing torch, lerobot or a device driver. It is a port of B3 `lerobot-k27`
`robots/k27/policy_adapter.py` with the `lerobot.inference` types replaced by
plain dataclasses, and vectors default to the **ecosystem order** `L7, LG, R7,
RG` (see `docs/K27-ACTION-ORDER.md`).

| function | direction | result |
|---|---|---|
| `policy_features(camera_streams=...)` | serving feature description | `(features, action_feature)` |
| `bridge_state_vector(state, order=...)` | bridge `k27.vla.observation` → 16-D | `np.float32[16]` |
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
