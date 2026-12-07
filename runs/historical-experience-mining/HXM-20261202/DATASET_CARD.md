# Dataset card — JCR-MMR-002 legacy dual-arm teleop corpus

> Run `HXM-20261202`. Operator-side, local offline use only.
> `license.dataset=owner-authorized`, `consent=not-recorded`, `redistribution=none`.

## Identity

| field | value |
|---|---|
| ecosystem profile | `jcr-mmr-002` (display `JCR-MMR-002`; legacy alias `jcr-mmr-002`) |
| source | 2026-08/09 JCR-MMR-002 teleop exports (`olddatasets/数据集备份`) |
| native store | 8 canonical datasets + 4 demo slices, `jcheng.dataset.v1` |
| raw visual store | 8 LeRobot v3 exports, videos present |

## Scale

| field | value |
|---|---|
| datasets | 8 |
| episodes | 978 |
| frames | 565,253 (source 566,231; one startup frame dropped per episode) |
| teleop duration | 6.28 h @25 Hz |
| action/state | 16-D absolute joint targets: left j1–j7 + gripper, right j1–j7 + gripper |
| cameras | front, wrist_left, wrist_right; 640x480 @25 fps; 155 files; 19.25 h; 30.0 GB |
| tasks | 7 labels (generic dual-arm manipulation, Coca-Cola / Sprite / BE WTR / lemon tea shelf picks) |

## Provenance and truth

- `source_class: own-real`.
- `state.truth: commanded`; `state.truth_source: command_cache` — the state is
  robot-reported feedback merged by the legacy exporter, **not** an independent
  bus read.
- `action` is the teleop command target.
- `outcome: unknown` for every episode; there are no success/failure labels.
- Calibration: joint envelope from the Ti5 site soft limits union the observed
  teleop envelope; gripper normalised 0..1 with `stroke_m: null`.

## Known properties and issues

- **No dual-gripper episode**: 130 left-gripper, 848 right-gripper, 0 both.
  Early sessions alternate arms; 0818 onward uses only the right gripper.
- 1,508 source timestamp gaps >100 ms, all in `0813-120-fix`; the native clock is
  regularised at 25 Hz and the gaps remain visible in `source.timestamp_ms`.
- 4 near-duplicate episode pairs at the DTW p1 threshold, all adjacent retries;
  split by episode/session, never by frame.
- Video header frame counts and durations match `meta/episodes` exactly for all
  155 files; all 8 canonical datasets load in LeRobot with 3 camera features.
- The raw `0813-40-raw` subset has no complete metadata and is excluded.

## Intended use

- Offline action-sequence modelling, motion statistics, primitive discovery.
- Offline visual representation learning with the 3 cameras.
- Runtime stress testing with historical command trajectories (mock/offline).

## Not intended / not supported

- Physical joint accuracy, dynamics, or compliance claims.
- Task-success, grasp-success, or closed-loop policy claims.
- Dual-arm grasp coordination claims.
- Metric TCP or calibration claims.
- Any real-robot motion or deployment without separate per-session authorization.

## Splits used in this run

- Primary cross-session: train `0813/0814/0815/0817`, validation `0818`, test `0826`.
- Extra held-out sessions: `0826-200`, `0902`.
- Visual ACT: train 34 episodes of `0826-200`, evaluate `0826-200` ep 40–49 and
  `0902` ep 0–19.

## Evidence

`DATASET_AUDIT.md`, `dataset_inventory.json`, `dataset_quality_report.json`,
`data/visual_recovery.json`, `data/visual_audit.json`.
