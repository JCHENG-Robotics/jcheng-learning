# OwnerTeleop JCR-MMR-002 corpus import (`owner-teleop_pipeline/`)

Status: **verified on the full canonical corpus** (2026-12-03, L1: software +
local files, no robot access). This document covers the 2026-09..11 OwnerTeleop
teleop corpus audited in
`phase0-audit/A18-owner-teleop-pipeline-2026-12-03.md`. It reuses the A17
`import-legacy-dualarm` path and the `jcr-mmr-002` profile (alias `jcr-mmr-002`);
no new profile or importer was needed.

## Corpus

Source: `/home/ums-xu/Convert_to_LerobotDataset/owner-teleop_pipeline` on
`192.168.5.3` (not the Ti5 Orin), copied to
`olddatasets/数据集备份/owner-teleop_pipeline/` on 2026-12-03 (56 GB / 77,938 files,
rsync dry-run clean).

| D | folder | role | eps | frames | native dataset_id |
|---|---|---|---:|---:|---|
| D55 | `0930` | subset of D56 | 171 | 121,212 | — |
| D56 | `1003` | canonical | 278 | 183,246 | `jcr-mmr-002-20261003-dualarm-278` |
| D57 | `1012-color` | canonical | 63 | 38,067 | `jcr-mmr-002-20261012-color-63` |
| D58 | `1012-min` | duplicate of D57 | 63 | 38,067 | — |
| D59 | `1014` | canonical | 64 | 34,510 | `jcr-mmr-002-20261014-dualarm-64` |
| D60 | `1015` | canonical | 41 | 20,652 | `jcr-mmr-002-20261015-dualarm-41` |
| D61 | `1015-deep` | depth derivative of D60 | 41 | 20,652 | — |
| D62 | `1109` | canonical | 22 | 19,356 | `jcr-mmr-002-20261109-cookie-22` |
| D63 | `1123` | aggregate of D56+D59+D60 | 383 | 238,408 | — |
| D64 | `raw_robot_dataset` | raw input (1109) | 22 segments | — | — |

Canonical corpus: **468 episodes / 295,831 frames / 3.282 h**, five tasks
(BE WTR, Coca-Cola, Sprite, Fanta bottles; cookie-package handover).

## Format and name handling

Same LeRobot v3.0 shape as A17: 16-dim state/action (7+7 joints + two
normalized grippers), 25 fps, three AV1 cameras (`front`, `wrist_left`,
`wrist_right`), `robot_type=dual_arm_grippers`. Names use the A17 "grouped"
variant (`robot_arm.left_arm_joint_1..7`, `robot_gripper.left_gripper`), which
the existing semantic-name mapping already accepts. Grippers are normalized
0..1 with no metric stroke; truth is `commanded` / `command_cache`.

`1015-deep` carries three extra embedded depth image features in parquet;
`include_images` rejects embedded images, so depth is registered but not
imported (use the color D60 dataset for now).

## Profile change (0.2.0)

A18 commands exceed the A17 envelope on five dimensions. The profile bounds
are data bounds (not motion authority) and were widened outward:

| joint | A17 bound | A18 observed | 0.2.0 bound |
|---|---|---|---|
| left_joint6 lower | -0.8 | -1.431 | -1.5 |
| left_joint7 upper | 0.9 | 1.714 | 1.8 |
| right_joint2 lower | 0.5 | 0.402 | 0.4 |
| right_joint5 upper | 1.1 | 1.164 | 1.2 |
| right_joint6 lower | -0.7 | -1.187 | -1.2 |

left_joint7 lower was also widened to -1.5 (observed -1.456). The runtime still
clamps to the Ti5 `hardware.conf` soft limits.

## Validator change

`DQ-V06` (action jump) used `0.5 × (upper - lower)` for every profiled joint,
so a normalized gripper (0..1) closing by 0.5–0.6 in one frame was rejected as
an action jump even though it is normal actuation. Normalized joints now use
the full range (1.0) as the threshold; revolute joints keep 0.5 × range. The
gate still rejects impossible >1.0 normalized steps.

## Provenance overrides

`import-legacy-dualarm` now accepts `--origin-catalog`, `--source-revision` and
`--calibration-source` so the A17 defaults do not leak into A18 datasets. A17
invocations keep the old defaults.

```bash
uv run jcheng-dataset import-legacy-dualarm \
  "…/olddatasets/数据集备份/owner-teleop_pipeline/1003" \
  --out "…/phase1-owner-teleop-jcr-mmr-002/native" \
  --dataset-id jcr-mmr-002-20261003-dualarm-278 \
  --operator-session-id owner-teleop-jcr-mmr-002-2026-09-11 \
  --authorization-ref A18-owner-teleop-pipeline-2026-12-03 \
  --origin-catalog phase0-audit/A18-owner-teleop-pipeline-2026-12-03/catalog.yaml \
  --source-revision a18-1003 \
  --calibration-source "Ti5 hardware.conf union observed 2026-08 (A17) + 2026-09..11 (A18) teleop envelope"
```

## Result

Five native datasets, metadata/state-action only (no PNG materialization),
**468 episodes / 295,831 frames**, each `SHA256SUMS` verified and quality
`pass`:

| dataset_id | eps | frames | root_sha256 |
|---|---:|---:|---|
| `jcr-mmr-002-20261003-dualarm-278` | 278 | 183,246 | `sha256:99b319de…26fa2` |
| `jcr-mmr-002-20261012-color-63` | 63 | 38,067 | `sha256:08d5b766…18028` |
| `jcr-mmr-002-20261014-dualarm-64` | 64 | 34,510 | `sha256:7129c2d6…be00b` |
| `jcr-mmr-002-20261015-dualarm-41` | 41 | 20,652 | `sha256:362f7ff7…157c1` |
| `jcr-mmr-002-20261109-cookie-22` | 22 | 19,356 | `sha256:aa3374cd…cae6f` |

Evidence lives outside the repository in `phase1-owner-teleop-jcr-mmr-002/` (`native/`,
`quality/`, `manifests/native-sha256.tsv`).

## Boundaries

- No robot access, no motion; L1 only.
- State is a merged command/feedback cache, not an independent measurement.
- Depth and videos are registered but not materialized; images can be decoded
  per episode later with `--images --dedup-images`.
- License `owner-authorized`, consent `not-recorded`; public release blocked.
- Data stays outside git.

## Annotation and QA

The optional annotation/QA stage is `jcheng_learning.annot` (extra `annot`); it
reads the same LeRobot v3 root and writes detections/QA outside the repository.
See `docs/m4/01-OFFLINE-ANNOT.md`. The 1015 dataset rights and the AGPL
boundary still apply.
