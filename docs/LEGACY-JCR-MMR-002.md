# Legacy JCR-MMR-002 dual-arm import (`olddatasets/`)

Status: **verified on a real episode** (2026-12-02, L1: software + local files,
no robot access). This document covers the 2026-08/09 JCR-MMR-002 teleop corpus
audited in `phase0-audit/A17-olddatasets-2026-12-02.md`. The 2026-09..11 OwnerTeleop
corpus (A18) reuses this importer and the `jcr-mmr-002` profile; see
[docs/OWNER-TELEOP-JCR-MMR-002.md](OWNER-TELEOP-JCR-MMR-002.md) for its envelope/provenance deltas.

## Why a dedicated path

The legacy exports are LeRobot v3.0, but they do not match any existing
learning profile:

- 16 dimensions = 14 arm joints + 2 grippers, not the 6/7-dim single-arm
  profiles;
- the 0813 export uses `robot_arm.arm_left_joint_01` names and an interleaved
  `L7, LG, R7, RG` layout;
- the 0814+ exports use `robot_arm.left_arm_joint_1` names and a grouped
  `L7, R7, LG, RG` layout;
- the grippers are normalized 0..1 with no metric stroke;
- `observation.state` is robot-reported feedback merged by
  `Convert_to_LerobotDataset`, not an independently measured bus read.

The generic `import` path rejects these names; this module normalises them by
semantic name and writes the native `jcheng.dataset.v1` store.

## Profile

`src/jcheng_learning/profiles/jcr-mmr-002.yaml`

- Ecosystem identity: **`jcr-mmr-002`** (`display_name: JCR-MMR-002`);
  `jcr-mmr-002` is a `legacy_aliases` entry and still resolves.
- `dataset_id` (`jcr-mmr-002-*`) and the per-frame `space_id`
  (`jcr-mmr-002.*.v1`) are frozen legacy identifiers: they are provenance
  and are embedded in the frames. Do not rename them.

- `dof: 16`, `has_gripper: false`; the two grippers are prismatic joints in
  `normalized` 0..1 space (the schema's single-gripper field cannot represent
  two grippers).
- Canonical order: `left_joint1..7`, `left_gripper`, `right_joint1..7`,
  `right_gripper`.
- Joint bounds are the union of the Ti5 site `hardware.conf` soft limits and
  the observed 2026-08 teleop command envelope, rounded outward. **They are
  data bounds, not motion authority**; the runtime still clamps to
  `hardware.conf`.
- Cameras: `front`, `wrist_left`, `wrist_right`, 640x480, 25 Hz.

Observed teleop commands exceed the site j6/j7 soft limits (right j7 reaches
-1.265..1.477 rad), so importing with the site limits directly would reject
valid recorded episodes. This divergence is recorded in the profile comments
and in A17.

## Identity (2026-12-02)

The learning profile is `jcr-mmr-002` (display `JCR-MMR-002`); `jcr-mmr-002`
is a legacy alias. The 8 canonical datasets and 4 demo slices were
re-identified in place: `robot.adapter_id` / `profile_id` now read
`jcr-mmr-002`, their `SHA256SUMS`, root hashes and quality reports were
regenerated, and `manifests/native-sha256.tsv` was updated. Frames were not
rewritten: the `space_id` (`jcr-mmr-002.*.v1`) and `dataset_id` (`jcr-mmr-002-*`)
stay frozen as legacy schema/provenance identifiers.

## Name mapping

The importer takes the leaf after the last `.` and accepts:

| legacy leaf | semantic |
|---|---|
| `arm_left_joint_01` / `arm_right_joint_02` | `left_joint1` / `right_joint2` |
| `left_arm_joint_1` / `right_arm_joint_7` | `left_joint1` / `right_joint7` |
| `left_arm_joint_1.pos` / `left_gripper.pos` | `left_joint1` / `left_gripper` (B3) |
| `teleop_arm_left_joint_01` / `teleop_arm_right_joint_02` | `left_joint1` / `right_joint2` |
| `left_gripper` / `right_gripper` | `left_gripper` / `right_gripper` |

It builds an index permutation from the source names, then writes every frame
in the profile order. It never assumes a column order. Unknown names, missing
names, duplicate semantic names and values outside the profile envelope are
rejected fail-closed. The `.pos` suffix used by B3 `lerobot-jcr-mmr-002` datasets is
stripped before the leaf mapping, so B3-exported datasets import directly.

## B3 (`lerobot-jcr-mmr-002`) order

The 3090 `lerobot-jcr-mmr-002` fork keeps the grouped B3 order `L7, R7, LG, RG`
(`JCR_MMR_002_ACTION_FIELDS`), i.e. the 0814 source layout, not the ecosystem profile
order `L7, LG, R7, RG`. B3-exported **datasets** import directly because the
importer maps by semantic name (including the `.pos` suffix); checkpoints and
policy features crossing that boundary must permute explicitly with
`jcheng_learning.jcr_mmr_002_order` (`b3_to_ecosystem` / `ecosystem_to_b3`,
`validate_b3_action_names`). The module has no lerobot dependency. See
[JCR-MMR-002-ACTION-ORDER.md](JCR-MMR-002-ACTION-ORDER.md).

## Truth and provenance

- `source_class: own-real`
- `state.truth: commanded`, `state.truth_source: command_cache` — the legacy
  state is robot feedback/command cache, not a verified measurement.
- `operator_session_id: legacy-dualarm-2026-08` and
  `authorization_ref: A17-olddatasets-2026-12-02` are provenance references,
  not a per-session motion authorization.
- `license.dataset: owner-authorized`, `consent: not-recorded`,
  `redistribution: none`. Public release remains blocked until consent/license
  are recorded.
- Calibration block: joint envelope + `gripper: normalized 0..1, stroke_m: null`.
- The source meta/data SHA-256 digest and video file list are recorded in
  `provenance.json`; full video hashes live in the A17 catalog
  (`manifests/canonical.sha256`).

## Commands

Metadata/state-action only (fast; no video decode):

```bash
uv run jcheng-dataset import-legacy-dualarm \
  /path/to/olddatasets/数据集备份/0826 \
  --out /path/to/native \
  --episodes 74 \
  --dataset-id jcr-mmr-002-20260819-0826-cumulative-181-ep074 \
  --catalog-dataset-id jcr-mmr-002-20260819-0826-cumulative-181
```

With images (decodes the three AV1 streams to PNG; slow and large):

```bash
uv run jcheng-dataset import-legacy-dualarm \
  /path/to/olddatasets/数据集备份/0826 \
  --out /path/to/native \
  --episodes 74 \
  --dataset-id jcr-mmr-002-20260819-0826-cumulative-181-ep074-images \
  --images --dedup-images
```

`--dedup-images` drops a frame when any camera repeats the previous kept image
and re-times the kept frames to nominal fps. The real 0826 episode 74 needed
this: 298 source frames → 255 kept, duplicate-image failure removed, quality
`pass`.

Episode selection accepts `0`, `0,2,5-7` and `--max-episodes`.

## Verified slice (2026-12-02)

| case | result |
|---|---|
| `0813-120-fix` ep 0, no images | 943 frames, state/action reordered, quality `pass` |
| `0826` ep 74, no images | 298 frames, reordered, quality `pass` |
| `0826` ep 74, images | 298 frames / 894 PNG, quality `degraded` (`DQ-I08` duplicate image) |
| `0826` ep 74, images + dedup | 255 frames, 262 MB, quality `pass` |
| full canonical corpus, no images, `--drop-startup-frames 1` | 978 eps / 565,253 frames / ~470 MB / 8/8 datasets `pass` (~95 s total) |

The full-corpus run exposed one source-data transient: four datasets had a
single frame-1 action jump (right joint 4 1.66–1.74 rad, or right gripper
0.76) that trips `DQ-V06`. `--drop-startup-frames 1` drops the leading
teleop-initialization frame from every episode (978 frames total) and is
recorded in `provenance.json`; all 8 datasets then pass.

The full-image import of all 978 episodes is a separate long task: the
verified slice decoded 298 frames in ~70 s, so 566k frames × 3 cameras is
roughly 30–40 hours and hundreds of GB of PNG. Use `--no-images` (default) for
the full state/action corpus, or select episodes. The verified full-corpus
native store (no images) is at
`3P1_renew/phase1-legacy-dualarm/native/`; it is an operator-side dataset root,
not a repository artifact.

## Tests

`tests/test_legacy_dualarm_import.py` covers the profile, both layouts, name
permutation, native validation, image decode, dedup, unknown names and
out-of-envelope rejection.
