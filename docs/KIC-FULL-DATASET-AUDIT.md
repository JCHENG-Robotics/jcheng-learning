# KIC G1.2 — full historical dataset audit

Task: `TASK-KIC-20261208-G12-G2R1`  
Mode: read-only. No raw data was modified.

## 1. Coverage

Ten accessible PiPER X datasets were audited at metadata/state level; the
three 14-D bimanual sets were additionally processed with per-arm FK.

| Dataset | Format | Episodes | Frames | Schema | Evidence grade | Origin / recorder |
|---|---|---:|---:|---|---|---|
| `1119` | LeRobot v3 | 100 | 90,268 | 14-D `bi_piper_follower` | INFERRED | external `PiPER-ums-piper-real-machine`; no manifest |
| `1123-50` | LeRobot v3 | 50 | 45,363 | 14-D `bi_piper_follower` | INFERRED | external; no manifest; right arm inactive |
| `1124-100` | LeRobot v3 | 101 | 63,241 | 14-D `bi_piper_follower` | INFERRED | external; no manifest; right arm partially active |
| `1127` | LeRobot v3 | 86 | 44,879 | 7-D `piper_follower_fb` | INFERRED | external; no manifest |
| `1127-20` | LeRobot v3 | 20 | 9,600 | 7-D `piper_follower_fb` | INFERRED | external; no manifest; G1 K1 |
| `1127-merged-local` | LeRobot v3 | 106 | 54,479 | 7-D `piper_follower_fb` | INFERRED | merge of 1127 + 1127-20; overlapping, not independent |
| `piper_20261127_194139` | LeRobot v3 | 9 | 6,088 | 7-D `piper_follower_fb` | INFERRED | external; no manifest |
| `piper_20261127_215127.bak...` | LeRobot v3 | 22 | 9,662 | 7-D `piper_follower_fb` | INFERRED | backup; overlaps the 1127 sets |
| `piper_20261129_085556_train` | LeRobot v3 | 51 | 26,127 | 7-D `piper_follower_fb` | **VERIFIED** | manifest names source `/home/ckw/.../piper_20261129_085556` |
| `own-real-piper_x-20261129-000004` | `jcheng.dataset.v1` | 51 | 25,541 | canonical 7-D SI | **VERIFIED representation / measurement claim not independent** | native provenance + bus-read claim |

`VERIFIED` here means the representation/mapping is traceable to the recorder
manifest and, for the reference raw capture, to the canonical native sequence.
It does **not** mean physical calibration.

## 2. 1127-20 provenance recovery

Searches performed:

- dataset directory, parent project, external drive and JCHENG repositories;
- Git history/worktrees for `1127-20`, `MotorCalibration`, `RANGE_M100_100`,
  `piper_follower_fb`;
- external-drive recycle-bin conversion project.

Result:

- no `1127-20` recorder manifest, `MotorCalibration` file, session identity or
  hardware serial was found;
- the only recovered conversion project is for a **different** 7-axis,
  16-DOF dual-arm robot (`robot_type=dual_arm_grippers`, 25 fps, scale 1.0).
  It is **not** PiPER X and must not be used as provenance for 1127-20;
- the 7-D `piper_follower_fb` map remains inferred from the verified sibling
  reference recorder.

### Evidence recovery checklist

1. Recorder repository + commit SHA used for the `1127-20` session.
2. `lerobot_robot_piper` / `piper_follower` calibration file and per-arm
   `MotorCalibration` range min/max.
3. Session hardware identity (arm serial, gripper revision, camera serials).
4. Recorder config: `RANGE_M100_100` domain, gripper `0..100` scale, image
   dedup setting, nominal fps.
5. Raw source path before LeRobot export and the conversion command.
6. Operator session/authorization and time base.

Until these exist, `1127-20` cannot be upgraded from INFERRED.

## 3. 7-D dataset semantics

All 7-D sets share feature names `joint1.pos..joint6.pos, gripper.pos` and
`piper_follower_fb` at 30 fps. The verified reference capture proves the
normalized→calibrated→radian arithmetic for its session. The other sets have no
manifest, so:

- joints: `RANGE_M100_100` **INFERRED**, not verified;
- gripper: `0..100` **INFERRED**; direction per dataset **UNKNOWN** except
  `1127-20` (inverted, inferred from its sequence);
- command/state: state is a measured candidate; action is a command candidate;
  independent proof is absent;
- images: dedup history is known only for the reference capture.

## 4. Image-level dedup verification (reference capture)

Reproduced with the actual videos and the importer rule:

- 26,127 raw frames → 25,541 kept; 586 dropped;
- 586 dropped exactly; 492 duplicate-state, 94 unique-state;
- all 51 episodes' kept counts match the native dataset;
- all kept canonical state sequences match exactly;
- sampled native PNG pixel hashes match the raw decoded frames;
- duplicate-camera counts: top 381, left wrist 242 (a frame can duplicate in
  either camera);
- 94 unique-state drops: 5 during gripper motion; state jumps across the drop
  are ≤0.00916 versus a baseline one-frame step median of 0.01446;
- native re-timing compresses the timeline by 19.53 s total (max 0.93 s per
  episode).

Interpretation: **static kinematic states are exact; the native training
timeline is compressed.** A short gripper phase can lose a frame, and the
action/state pair stays paired but moves earlier relative to the raw timeline.
This is a temporal-dataset bias, not a kinematic mapping error.

Evidence: `evidence/20261208_kic_g12/image_dedup_audit.json`.

## 5. 14-D bimanual identity

Audited `1119`, `1123-50`, `1124-100` with per-arm FK at 1/10 stride.

| Dataset | Left activity (max joint σ) | Right activity | Left/right limit violations |
|---|---:|---:|---:|
| `1119` | 45.45 | 35.88 | 0 / 0 |
| `1123-50` | 38.06 | 0.012 | 0 / 0 |
| `1124-100` | 40.14 | 17.02 | 0 / 0 |

- Names explicitly declare `left_*` then `right_*`; physical identity is not
  independently verified.
- Per-arm normalized→radian FK is plausible with zero limit violations.
- `1123-50` right arm is effectively inactive; it must not be treated as a
  second active arm. `1124-100` right arm is partially active.
- Relative wrist pose under a **model-default identity base transform** spans
  large ranges (e.g. 1119 relative translation up to ~0.45 m); this is not a
  physical inter-arm extrinsic.
- Swapping the 7-D blocks changes wrist positions by 0.50–0.77 m mean
  (max 1.70–1.87 m); no independent evidence selects left/right.
- A shared 14-D row is simultaneous by construction, not proof of hardware
  clock synchronization.
- Handover semantics: no labels; UNKNOWN.

Availability:

| Capability | Status |
|---|---|
| Per-arm FK | INFERRED |
| Joint ordering | DOCUMENTED by names |
| Left/right identity | AMBIGUOUS |
| Inter-arm extrinsic | UNKNOWN / NOT VERIFIED |
| Synchronization | UNKNOWN |
| Handover semantics | UNKNOWN |
| Bimanual canonical reconstruction | PARTIAL |

Evidence: `jcheng-simulation/evidence/20261208_kic_g12/bimanual_audit.json`.

## 6. What remains unknown

- 1127-20 recorder provenance and calibration.
- Physical signs/zeros/TCP/gripper gap for all sets.
- Inter-arm base extrinsic and synchronization for 14-D sets.
- Whether the 7-D and 14-D families share the same recorder calibration.
- Temporal impact on learned policies from the 19.53 s native re-timing.
- Any independent physical observation (K2).

No dataset was upgraded to VERIFIED without traceable evidence.
