# JCR-MMR-002 16-D action order (B3 vs ecosystem)

Two JCR-MMR-002 orders exist. Never mix them by column index.

| | order | fields |
|---|---|---|
| **B3 / `lerobot-jcr-mmr-002`** (`JCR_MMR_002_ACTION_FIELDS`) | `L7, R7, LG, RG` | left arm 1–7, right arm 1–7, left gripper, right gripper |
| **Ecosystem** `jcr-mmr-002` / `jcr-mmr-002` | `L7, LG, R7, RG` | left arm 1–7, left gripper, right arm 1–7, right gripper |

The legacy JCR-MMR-002 importer normalises both source layouts by semantic name into
the ecosystem order. The B3 fork (Apache-2.0, lerobot 0.7.1) keeps the grouped
B3 order for checkpoints and policy features, so a checkpoint/dataset crossing
the boundary needs an explicit permutation.

## API

```python
from jcheng_learning.jcr_mmr_002_order import (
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

## Checkpoint validation

`jcheng_learning.inference.jcr_mmr_002_checkpoint.validate_jcr_mmr_002_checkpoint(path)` reads
`policy_preprocessor.json`, `config.json` and the normalizer safetensors header
without loading tensors or importing torch/lerobot:

- normalizer `observation.state.q01` / `action.q01` must be 16-D;
- `action_feature_names` must map to the B3 `L7, R7, LG, RG` order;
- the report includes the ecosystem-order names and whether the config feature
  shapes need in-memory correction; nothing is written.

The actual policy construction still lives behind the lerobot 0.7.x boundary.

## Event mapping

Sealed JCR-MMR-002 events can be projected to the 16-D ecosystem order with
`jcheng_learning.lerobot.jcr_mmr_002_events` (`state_vector`, `action_vector`,
`event_to_frame`). It accepts the B3 event fields and returns `L7, LG, R7, RG`;
the pure projection does not read media or write a dataset. See
[JCR-MMR-002-EVENTS.md](JCR-MMR-002-EVENTS.md).

## Boundary

- The adapter and checkpoint validator are pure. The B3 checkpoint loader itself
  depends on the B3 fork's `PolicyRunner`/`FeatureSpec`; the ecosystem pins
  upstream lerobot commit `712d75a8` (0.7.1), whose inference/policy surface is
  import-verified by `tests/test_lerobot_loader_compat.py`. The B3 runtime still
  lives outside this repository.
- B3 `jcr_mmr_002_robot` / `event_stream` / `policy_runtime` are not imported; they
  overlap with `jcheng-system` / `jcheng-learning` semantics and need a
  feature-level diff.
