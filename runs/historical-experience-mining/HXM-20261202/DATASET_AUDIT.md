# Dataset audit — legacy JCR-MMR-002 dual-arm corpus

> Run `HXM-20261202`. Truth class: `state.truth=commanded`, `state.truth_source=command_cache`.
> This document does **not** claim measured joint state, dynamics, or task success.

## 1. Verified scale

| metric | value |
|---|---|
| datasets | 8 |
| episodes | **978** |
| frames | **565,253** |
| teleop hours @25 Hz | 6.281 |
| action dimensions | 16 (7+1 per arm) |
| task labels | 7 |
| cameras | front, wrist_left, wrist_right (640x480 @25 fps) |
| video files / hours / bytes | 155 / 19.252 h / 30.0 GB |

The counts re-derive the native manifest exactly: **8 datasets, 978 episodes, 565,253 frames**
(one startup frame dropped per episode from a 566,231-frame source).

## 2. Per-dataset inventory

| dataset | eps | frames | hours | task | dup frame frac | gaps >100 ms | median |action-state| rad |
|---|---|---|---|---|---|---|---|
| jcr-mmr-002-20260812-dualarm-123 | 123 | 85,214 | 1.038 | dual arm manipulation | 0.0000 | 1508 | 0.00231 |
| jcr-mmr-002-20260814-coke-17 | 17 | 12,153 | 0.135 | Take a 500ml bottle of Coca-Cola from  | 0.0000 | 0 | 0.00129 |
| jcr-mmr-002-20260815-dualarm-117 | 100 | 67,761 | 0.752 | dual arm manipulation | 0.0000 | 0 | 0.00203 |
| jcr-mmr-002-20260817-coke-29 | 29 | 17,856 | 0.198 | Take a 500ml bottle of Coca-Cola from  | 0.0000 | 0 | 0.00275 |
| jcr-mmr-002-20260818-coke-sprite-102 | 102 | 51,974 | 0.576 | Take a 500ml bottle of Coca-Cola from  | 0.0000 | 0 | 0.00572 |
| jcr-mmr-002-20260819-0826-cumulative-181 | 181 | 86,791 | 0.962 | Pick up the 250ml Vita Lemon Tea carto | 0.0000 | 0 | 0.00321 |
| jcr-mmr-002-20260827-0828-bewtr-200 | 200 | 121,331 | 1.346 | Pick up the 500ml “BE WTR” water bottl | 0.0000 | 0 | 0.00343 |
| jcr-mmr-002-20260827-0831-cumulative-226 | 226 | 122,173 | 1.355 | Pick up the 500ml Coca-Cola bottle. Ta | 0.0000 | 0 | 0.00399 |

`jcr-mmr-002-20260815-dualarm-117` imports source episodes 17..116 (100 of 117); the other
17 source episodes are deliberately outside the native corpus. The raw visual
coverage table in `VISUAL_DATASET_RECOVERY.md` shows the 117 source episodes.

## 3. Integrity checks

| check | result |
|---|---|
| counts vs native SHA manifest | **match, 8/8** |
| NaN / Inf | 0 / 0 |
| state outside profile envelope | 0 |
| action outside profile envelope | 0 |
| exact duplicate action sequences | 0 |
| duplicate consecutive state frames | 0 |
| source dt median / p99.9 | 40.0 ms / 120.0 ms |
| gaps >100 ms | 1508 (all in `jcr-mmr-002-20260812-dualarm-123`) |
| video headers decodable | 155 files, 155 ok |
| camera alignment error | |err| p50 6.0 ms, p95 17.0 ms, max 38.0 ms |

The 1,508 timestamp gaps in `0813-120-fix` are a source-recording transient, not a
native import artifact: the native frames carry a regularised 25 Hz clock and the
raw `source.timestamp_ms` shows the gaps. Episodes containing them are listed in
`data/anomalies.json`.

## 4. Semantics that change downstream conclusions

1. **Single-gripper episodes only.** 130 episodes close the left gripper, 848 the
   right, and **none** close both. Early sessions alternate arms; from 0818 on the
   left gripper is exactly 0 for the whole session. The corpus is not dual-grasp data.
2. **State is a command cache.** `action` is the teleop target and `state` is the
   robot-reported feedback merged by the legacy exporter. The action-state gap is
   only 1.3–5.7 mrad, consistent with a cache, not an independent measurement.
3. **Gripper is normalised 0..1 with no metric stroke.** No jaw-gap or force claim
   is supportable.
4. **Task labels are partly generic.** `0813`, `0815` say "dual arm manipulation";
   `0814/0817/0818/0826/0826-200/0902` carry the shelf-pick object description.
5. **Video is complete but was never materialised as PNG.** The raw LeRobot v3
   export already holds it; the native store is metadata/state-action only.

## 5. Credibility matrix

| claim type | supported? | reason |
|---|---|---|
| episode/frame inventory | **yes** | re-derived and hash-pinned |
| action-sequence modelling | **yes** | command targets are complete and continuous |
| visual observation learning | **yes** | 3 cameras, 19.25 h, metadata-consistent video |
| camera/action timestamp alignment | **yes (bounded)** | p95 17 ms, max 38 ms |
| physical joint accuracy / dynamics | **no** | command cache, no bus read |
| task success / grasp success | **no** | no outcome labels; `outcome=unknown` |
| dual-arm grasp coordination | **no** | zero dual-gripper episodes |
| metric TCP / calibration | **no** | no cell calibration, no verified signs/zeros |

## 6. Licence and use

`license.dataset=owner-authorized`, `consent=not-recorded`, `redistribution=none`.
All processing in this run was local and offline. No data or model was uploaded.
Raw data stayed read-only; derived caches live under `$HXM_OPERATOR_ROOT`.

Figures: `figures/data/episode_lengths.png`, `task_distribution.png`,
`state_ranges.png`, `timing.png`, `state_action_gap.png`.
