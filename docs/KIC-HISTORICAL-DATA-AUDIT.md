# KIC G1.1 — PiPER X historical data audit

Task: `TASK-KIC-20261208-G1.1-G2R`  
Mode: read-only. No dataset was modified, re-timed or clipped.

## 1. Inventory

Ten datasets were discoverable in the authorised local/external roots:

| Dataset | Format | Episodes | Frames | Robot type | Semantic status | Manifest |
|---|---|---:|---:|---|---|---|
| `1119` | LeRobot v3 | 100 | 90,268 | `bi_piper_follower` | RAW_BIMANUAL_14D_INFERRED | no |
| `1123-50` | LeRobot v3 | 50 | 45,363 | `bi_piper_follower` | RAW_BIMANUAL_14D_INFERRED | no |
| `1124-100` | LeRobot v3 | 101 | 63,241 | `bi_piper_follower` | RAW_BIMANUAL_14D_INFERRED | no |
| `1127` | LeRobot v3 | 86 | 44,879 | `piper_follower_fb` | RAW_NORMALIZED_7D_INFERRED | no |
| `1127-20` | LeRobot v3 | 20 | 9,600 | `piper_follower_fb` | RAW_NORMALIZED_7D_INFERRED | no |
| `1127-merged-local` | LeRobot v3 | 106 | 54,479 | `piper_follower_fb` | RAW_NORMALIZED_7D_INFERRED | no |
| `piper_20261127_194139` | LeRobot v3 | 9 | 6,088 | `piper_follower_fb` | RAW_NORMALIZED_7D_INFERRED | no |
| `piper_20261127_215127.bak...` | LeRobot v3 | 22 | 9,662 | `piper_follower_fb` | RAW_NORMALIZED_7D_INFERRED | no |
| `piper_20261129_085556_train` | LeRobot v3 | 51 | 26,127 | `piper_follower_fb` | RAW_NORMALIZED_7D_VERIFIED | yes |
| `own-real-piper_x-20261129-000004` | `jcheng.dataset.v1` | 51 | 25,541 | `piper_x` | CANONICAL_SI_VERIFIED | yes |

Machine-readable inventory:
`evidence/20261208_kic/historical_dataset_inventory.json`.

## 2. Semantic status definitions

- `RAW_NORMALIZED_7D_VERIFIED`: the documented `RANGE_M100_100` recorder
  mapping reproduces the canonical native sequence exactly and in order.
- `RAW_NORMALIZED_7D_INFERRED`: identical feature/schema/robot-type family, but
  no recorder manifest or per-session calibration file was found.
- `RAW_BIMANUAL_14D_INFERRED`: 14-D bimanual columns; unit, sign, zero and
  gripper conventions are not verified.
- `CANONICAL_SI_VERIFIED`: native SI representation. The **truth_source** claim
  still requires independent physical validation; it is not a measurement
  certificate.

## 3. Statistical units — do not mix denominators

| Population | Count | Meaning |
|---|---:|---|
| Reference raw frames | 26,127 | raw frames in `piper_20261129_085556_train` |
| Canonical native frames | 25,541 | imported frames after 586 duplicate-image drops |
| Reference raw frames skipped | 586 | documented image dedup |
| Skipped with a duplicated state | 492 | state also occurs elsewhere in native |
| Skipped with a unique state | 94 | the "94 residual" states |
| `1127-20` frames | 9,600 | 20 episodes, 30 fps |
| `1127-20` K1 frames | 9,600 | all valid under the recorder envelope |
| Ablation sample | 1,920 | 1-in-5 stride of the 9,600 frames |
| Ablation joint-frame denominator | 11,520 | 1,920 frames × 6 arm joints |
| Sign search sample | 960 | 1-in-10 stride |
| Identifiability Jacobian sample | 300 | historical states |

The 26,127 raw frames and 9,600 target frames are **different populations**.
No percentage comparison is made between them.

## 4. Residual analysis

The native state sequence is an exact ordered subsequence of the mapped raw
sequence:

- 25,541 / 25,541 native states matched in order;
- 0 native states unmatched;
- 586 skipped raw frames, exactly the documented dedup count;
- maximum matched absolute residual **0.0** (state values);
- 492 skipped frames have a state duplicated elsewhere in native;
- 94 skipped frames have a unique state in the raw sequence.

The 94 are therefore **dropped unique-state frames**, not conversion errors.
Their nearest native states differ in at most one or two joints; the median
signed difference is 0.000 for every joint. The maximum nearest residual is
0.0149 rad (J5), but that is a nearest-neighbour distance, not a mapping error.

Evidence:
`evidence/20261208_kic/residual_analysis.json` and `.md`.

## 5. Per-dataset semantics

### `1127-20`

- 7-D single-arm, `robot_type=piper_follower_fb`, 30 fps, per-episode relative
  timestamps.
- Arm `RANGE_M100_100` mapping inferred from the verified reference recorder.
- Gripper direction inverted relative to own-real: raw low = open, high =
  closed.
- No recorder manifest, hardware identity or calibration file.
- K1 reconstruction valid; K2/K3 BLOCKED.

### `piper_20261129_085556_train`

- 7-D single-arm, source `piper_20261129_085556`, manifest present.
- Documented calibration; 26,033 / 26,127 frames match the native states at
  5-decimal rounding, and the full ordered alignment is exact.
- Mapping is VERIFIED for this session; not automatically transferable.

### `own-real-piper_x-20261129-000004`

- Native `jcheng.dataset.v1`, rad/m.
- `state.truth=measured`, `truth_source=bus_read`; the G1 audit found the
  `measurements.jsonl` file is a copy of the state vector, so the "bus read"
  claim is not independent evidence.
- Canonical reference only; no physical pose validation.

### `1119`, `1123-50`, `1124-100`

- 14-D bimanual `bi_piper_follower`; no manifest.
- Not audited for units/signs/zeros in this task. They must not be merged with
  the 7-D single-arm data or treated as one population.

### `1127`, `1127-merged-local`, backups

- Same 7-D schema; no manifest.
- `1127-merged-local` is described as a merge of `1127` + `1127-20`; its rows
  overlap and must not be counted as independent episodes.
- Mapping status is INFERRED/UNKNOWN; not used in K1.

## 6. Missing metadata policy

For every dataset without a recorder manifest, the following remain UNKNOWN:

- recorder version and commit;
- hardware serial/identity;
- per-session `MotorCalibration`;
- command versus state semantics;
- gripper direction/zero;
- time-base synchronization across cameras.

UNKNOWN is not filled by inference in the machine-readable inventory. The
`1127-20` mapping is explicitly marked INFERRED, not VERIFIED.

## 7. What this audit does not establish

- It does not prove any dataset is physically correct.
- It does not establish joint signs, zero offsets, TCP or gripper gap.
- It does not make the 14-D bimanual datasets usable.
- It does not turn the native `truth_source=bus_read` claim into an independent
  measurement.
