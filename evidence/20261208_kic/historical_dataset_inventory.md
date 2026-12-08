# KIC G1.1 — PiPER X historical dataset inventory

Datasets found: **10**.

| Dataset | Format | Episodes | Frames | Robot type | Semantic status | Manifest |
|---|---|---:|---:|---|---|---|
| `1119` | LeRobot v3 | 100 | 90268 | bi_piper_follower | RAW_BIMANUAL_14D_INFERRED | False |
| `1123-50` | LeRobot v3 | 50 | 45363 | bi_piper_follower | RAW_BIMANUAL_14D_INFERRED | False |
| `1124-100` | LeRobot v3 | 101 | 63241 | bi_piper_follower | RAW_BIMANUAL_14D_INFERRED | False |
| `1127` | LeRobot v3 | 86 | 44879 | piper_follower_fb | RAW_NORMALIZED_7D_INFERRED | False |
| `1127-20` | LeRobot v3 | 20 | 9600 | piper_follower_fb | RAW_NORMALIZED_7D_INFERRED | False |
| `1127-merged-local` | LeRobot v3 | 106 | 54479 | piper_follower_fb | RAW_NORMALIZED_7D_INFERRED | False |
| `own-real-piper_x-20261129-000004` | jcheng.dataset.v1 | 51 | 25541 | piper_x | CANONICAL_SI_VERIFIED | True |
| `piper_20261127_194139` | LeRobot v3 | 9 | 6088 | piper_follower_fb | RAW_NORMALIZED_7D_INFERRED | False |
| `piper_20261127_215127.bak-before-delete-8-17` | LeRobot v3 | 22 | 9662 | piper_follower_fb | RAW_NORMALIZED_7D_INFERRED | False |
| `piper_20261129_085556_train` | LeRobot v3 | 51 | 26127 | piper_follower_fb | RAW_NORMALIZED_7D_VERIFIED | True |

## Semantic status legend

- `CANONICAL_SI_VERIFIED`: native SI representation; the state truth-source claim is still not independently verified.
- `RAW_NORMALIZED_7D_VERIFIED`: the reference recorder mapping is verified against the canonical native sequence.
- `RAW_NORMALIZED_7D_INFERRED`: same schema/robot type, no recorder manifest.
- `RAW_BIMANUAL_14D_INFERRED`: 14-D bimanual schema; unit/sign/zero mapping not verified.
- `UNKNOWN`: insufficient metadata.

The full per-dataset ranges, fingerprints and missing-metadata lists are in
`historical_dataset_inventory.json`. This inventory is read-only and does not
establish physical semantics for any dataset.
