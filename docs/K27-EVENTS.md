# K27 sealed-event 16-D mapping

B3 `lerobot-k27` projects sealed K27 events into LeRobot frames. This module
ports the pure 16-D part, without media, event-stream or dataset side effects.

## Event subset

```json
{
  "type": "robot_state",
  "left_arm":  {"joints": {"position": [7 floats]}},
  "right_arm": {"joints": {"position": [7 floats]}},
  "left_gripper":  {"opening": 0.0},
  "right_gripper": {"opening": 0.0},
  "command": {
    "left_arm":  {"joints": {"position": [7 floats]}},
    "right_arm": {"joints": {"position": [7 floats]}},
    "left_gripper":  {"opening": 0.0},
    "right_gripper": {"opening": 0.0}
  }
}
```

## API

`jcheng_learning.lerobot.k27_events`:

- `state_values(event)` / `state_vector(event)` — arms + gripper openings.
- `action_values(event, fallback=...)` / `action_vector(...)` — command arms;
  gripper slots are taken from the command when present, otherwise from the
  previous frame's B3-field fallback (or 0.0).
- `event_to_frame(event, fallback_action=...)` — `(state, action)`.

Both vectors are returned in the ecosystem `k27_dual_arm` order
`L7, LG, R7, RG`; event keys use the B3 field names
(`left_arm_joint_1.pos` ...). Missing joints, missing commands and non-finite
values are rejected.

## Boundary

- Extended body/neck/chassis fields are not part of the 16-D ecosystem profile;
  they are not mapped here.
- Media references, the K27 event stream, episode sealing and the dataset
  conversion/retry job remain outside this module. B3 `datasets/k27/conversion.py`
  is a reference, not imported code.
