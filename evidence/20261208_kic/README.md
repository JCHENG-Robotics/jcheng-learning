# KIC-20261208-G1 — dataset semantic evidence

Read-only audit of raw LeRobot v3 datasets. The source data was never modified.
This directory contains derived JSON and canonical reconstructions; no images or
raw parquet are copied.

| File | Dataset | Mapping applicability |
|---|---|---|
| `piper_20261129_085556_train.audit.json` | reference raw capture, 51 episodes / 26,127 frames | VERIFIED |
| `reference_frame_match.json` | documented reference mapping vs canonical native states | 26,033 / 26,127 matched at 5-decimal rounding (99.64%) |
| `1127-20.audit.json` | target historical capture, 20 episodes / 9,600 frames | INFERRED |
| `1127-20-reconstruction/manifest.json` | canonical 1127-20 mapping, per-episode validity and limits | INFERRED |
| `1127-20-reconstruction/canonical_trajectories.npz` | per-frame canonical state/action/timestamp/valid arrays | derived |
| `1127-20-reconstruction/canonical_trajectories.json.gz` | same arrays in inspectable JSON | derived |

## Key results

- The reference raw mapping `RANGE_M100_100` → `MotorCalibration` degrees →
  radians reproduces 26,033 / 26,127 canonical native states at 5-decimal
  rounding (99.64%); the first frame is exact. The residual is consistent with
  the 586-frame image dedup and floating-point rounding, not a physical claim.
- `1127-20` under that arm mapping: 9,600 / 9,600 frames valid, 0 firmware
  violations, 0 frames below the base plane, 63 frames beyond the narrower
  URDF J4 limit. The raw-as-degrees hypothesis has 3,287 firmware violations
  and 1,352 below-base frames in a 1-in-5 sample.
- `1127-20` gripper direction is inverted relative to own-real: raw low =
  open, raw high = closed. The inverted-gripper profile is applied; it remains
  INFERRED because no independent finger observation exists.

## Reproduce

```bash
# from the KIC learning worktree
PYTHONPATH=src python3 scripts/kic_piper_dataset_audit.py \
  --dataset /path/to/piper_20261129_085556_train \
  --out evidence/20261208_kic/piper_20261129_085556_train.audit.json \
  --applicability VERIFIED

PYTHONPATH=src python3 scripts/kic_piper_dataset_audit.py \
  --dataset /path/to/1127-20 \
  --out evidence/20261208_kic/1127-20.audit.json \
  --applicability INFERRED

PYTHONPATH=src python3 scripts/kic_reconstruct_piper.py \
  --dataset /path/to/1127-20 \
  --out-dir evidence/20261208_kic/1127-20-reconstruction \
  --mapping piper_m100_100_calibrated_inverted_gripper_v1 \
  --applicability INFERRED
```

`SHA256SUMS` covers the audit JSON and reconstruction manifest. The source
dataset fingerprints are inside the JSON files.
