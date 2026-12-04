# K27 16-D action order (B3 vs ecosystem)

Two K27 orders exist. Never mix them by column index.

| | order | fields |
|---|---|---|
| **B3 / `lerobot-k27`** (`K27_ACTION_FIELDS`) | `L7, R7, LG, RG` | left arm 1–7, right arm 1–7, left gripper, right gripper |
| **Ecosystem** `jcr-mmr-002` / `k27_dual_arm` | `L7, LG, R7, RG` | left arm 1–7, left gripper, right arm 1–7, right gripper |

The legacy K27 importer normalises both source layouts by semantic name into
the ecosystem order. The B3 fork (Apache-2.0, lerobot 0.7.1) keeps the grouped
B3 order for checkpoints and policy features, so a checkpoint/dataset crossing
the boundary needs an explicit permutation.

## API

```python
from jcheng_learning.k27_order import (
    B3_ACTION_FIELDS,
    ECOSYSTEM_ACTION_FIELDS,
    b3_to_ecosystem,
    ecosystem_to_b3,
    validate_b3_action_names,
    b3_fields_to_ecosystem_names,
)

eco = b3_to_ecosystem(b3_vector)        # len 16
b3 = ecosystem_to_b3(eco_vector)
validate_b3_action_names(ckpt_names)    # teleop_arm.* / teleop_gripper.* / *.pos
b3_fields_to_ecosystem_names(B3_ACTION_FIELDS) == ECOSYSTEM_ACTION_FIELDS
```

The module has no lerobot/torch dependency; it is safe for base tooling and
tests.

## Boundary

- This is the adapter only. The B3 checkpoint loader itself depends on the
  B3 fork's `PolicyRunner`/`FeatureSpec` (lerobot 0.7.1); the ecosystem pins
  lerobot 0.7.0, so the loader is not imported until that compatibility is
  resolved.
- B3 `k27_robot` / `event_stream` / `policy_runtime` are not imported; they
  overlap with `jcheng-system` / `jcheng-learning` semantics and need a
  feature-level diff.
