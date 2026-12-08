# KIC G1.1 evidence — learning

Additions to the G1 `20261208_kic` evidence directory. The G1 files are
unchanged; their `SHA256SUMS` entries remain valid.

| File | What it is |
|---|---|
| `residual_analysis.json` / `.md` | Ordered alignment of reference raw vs canonical native; 94 unique skipped states explained |
| `historical_dataset_inventory.json` / `.md` | Ten accessible PiPER X datasets, explicit semantic status |
| `dtc_release_pose_revalidation.json` | DTC release cluster re-mapped into physical degrees |

## Key result

25,541 / 25,541 native states match in order; 0 unmatched; 0.0 maximum
residual. 586 raw frames are skipped by the documented dedup, 492 duplicate
states, 94 unique states. The 94 are not mapping errors.

## Reproduce

```bash
cd jcheng-learning/.worktrees/kic-g11-learning
PYTHONPATH=src python3 scripts/kic_residual_analysis.py \
  --raw /path/to/piper_20261129_085556_train \
  --native /path/to/own-real-piper_x-20261129-000004 \
  --out-dir evidence/20261208_kic
PYTHONPATH=src python3 scripts/kic_dataset_inventory.py \
  --root /path/to/local/datasets --root /path/to/external/PiPER/datasets \
  --out-dir evidence/20261208_kic
PYTHONPATH=src python3 scripts/kic_dtc_impact.py \
  --events /path/to/ums1127_20_events.json \
  --out evidence/20261208_kic/dtc_release_pose_revalidation.json
```
