# JCR-MMR-002 offline bottle annotation and QA

- **Type**: optional code/config landing (`annot` extra); **not** a runtime default
- **Date**: 2026-12-03
- **Source**: 5090 `~/PycharmProjects/JCR-MMR-002-Agent/jcr_mmr_002_agent/offline_annot/`
  (`common.py`, `detector.py`, `annotate.py`, `assemble.py`, `qa.py`,
  `config.yaml`) plus `jcr_mmr_002_agent/tools/audit_annotations.py` (read-only audit,
  not landed here)
- **Related**: [`docs/OWNER-TELEOP-JCR-MMR-002.md`](../OWNER-TELEOP-JCR-MMR-002.md) (the imported corpus),
  [`LICENSE-REVIEW.md`](../../LICENSE-REVIEW.md), the 5090 `HANDOFF_5090.md`

## 1. What it does

The pipeline labels the JCR-MMR-002 shelf-bottle datasets and QAs each demonstration:

| Module | Role |
|---|---|
| `common.py` | LeRobot v3 metadata/frames, gripper-close events from action dims 14/15, task→brand |
| `detector.py` | Two-stage detector: YOLO-World (open vocabulary) + DINOv2/HSV brand check |
| `annotate.py` | Per-camera JSONL annotation; resume from the last index; wrist cameras only around the gripper-close window |
| `assemble.py` | JSONL → `detections.parquet` (one row per box) |
| `qa.py` | Per-episode QA: shelf inventory, lift time vs close, wrist brand, ambiguity |

The offline detector is a deliberate port of the real-time `YOLO-World/stream.py`;
the tracking bookkeeping is replaced by the QA median filter. The annotation
config was written for the 1012-color corpus; the same code reads any LeRobot v3
root, and the landed profile targets the 1015 corpus.

## 2. Environment and commands

```bash
pip install -e '.[annot]'          # optional; pulls torch/timm/ultralytics/opencv/av
export JCR_MMR_002_DATASET_ROOT=/path/to/1015
export JCR_MMR_002_AGENT_ROOT=/path/to/JCR-MMR-002-Agent
export JCR_MMR_002_ANNOT_OUT=/path/to/out

python -m jcheng_learning.annot.annotate --camera front
python -m jcheng_learning.annot.annotate --camera wrist_left --only-episodes 0,3
python -m jcheng_learning.annot.assemble
python -m jcheng_learning.annot.qa
```

The same entry points are wired into the dataset CLI (the `annot` subcommands
lazy-import the extra, so the base `jcheng-dataset` install stays torch-free):

```bash
jcheng-dataset annot annotate --camera front
jcheng-dataset annot annotate --camera wrist_left --only-episodes 0,3
jcheng-dataset annot assemble
jcheng-dataset annot qa
jcheng-dataset annot audit --json out/audit.json
```

`annot audit` is the read-only port of the 5090 `audit_annotations.py`: it
reads the dataset metadata, action stream and annotation outputs, prints the
markdown report, and writes a machine-readable summary. Dataset root,
annotation dir, brands and fps default to the config; the 1012-calibrated
image/shelf constants can be overridden with `--image-size`, `--top-strip-y1`
and `--shelf-band`.

`load_config` expands the three environment variables and requires
`JCR_MMR_002_DATASET_ROOT`; `JCR_MMR_002_ANNOT_OUT` defaults to `annot_out`. The 1015 profile is
`src/jcheng_learning/annot/config/jcr_mmr_002_bottle_owner-teleop.yaml`.

The 1015 corpus is already imported as `jcr-mmr-002-20261015-dualarm-41` (41 eps /
20,652 frames); do not copy the dataset again. The older 1012-color corpus
(63 eps / 38,067 frames) is the source of the original config; its partial
`offline_annot/out/` run is stale and must not be resumed.

## 3. Licence and dataset boundary

- **Ultralytics YOLO-World is AGPL-3.0** for both code and the
  `yolov8*-worldv2.pt` weights. The `annot` extra is optional and non-default;
  no weights or brand reference images enter git; the operator supplies them
  under the AGPL or a commercial licence. Legal sign-off is required before any
  runtime default or image that contains Ultralytics.
- **DINOv2** is Apache-2.0 code (timm); its weight card terms should be recorded
  before redistribution.
- **1015** is OwnerTeleop-collected: `owner-authorized`, `consent: not-recorded`,
  `redistribution: none`; internal-only. Annotation outputs inherit this.
- The brand reference images have no recorded provenance; do not redistribute
  them.
- **Version drift**: the 5090 environment is torch 2.11 + ultralytics 8.4.193 +
  OpenCV 5.x; the AGX deployment used 8.3.241. The `annot` extra pins 8.3.241
  because 8.4.193 requires numpy>2.3.4 while this repository pins numpy==2.2.6;
  use 8.4.193 only in a separate environment. The `lerobot 0.6.1` wheel differs
  from this repository's `lerobot` 0.7.1 git pin. The numbers above are not a claim
  that the AGX stack is equivalent.

## 4. Tests and evidence

- `tests/test_annot_config.py` covers the path expansion, task→brand and the
  gripper-close event; `tests/test_annot_assemble.py` covers JSONL → parquet.
  Neither imports ultralytics.
- The detector/QA modules require the `annot` extra; they are not imported by
  the base package or the base test suite.
- 2026-12-04 full 1015 run (41 episodes × 3 cameras, 5090 `jcr-mmr-002act312`:
  torch 2.11 / ultralytics 8.4.193). `front` 20,652 frames / 162,896 boxes
  (91,536 kept); each wrist 2,583 frames (63-frame close-event window, all 41
  episodes match the expected window). `annot assemble` writes 184,281 boxes
  to `detections.parquet`; `annot qa` gives `OK 16 / AMBIGUOUS_MULTI 21 /
  WRIST_UNVERIFIED 4`; the audit exits 0 with **B1–B10 pass** (B10 is a
  "freeze the detector fingerprint" reminder, not an actual check). The
  evidence (3 JSONLs, parquet, QA report, 383 KB audit JSON) is
  project-workspace only
  (`phase1-piperx-absorb/verify-a1/jcr_mmr_002_annot_full/`), not distributed.
- The 25 QA flags are quality flags: 21 brand-ambiguity, 4 wrist-unverified.
  The 1012 delivery's 93.7% wrist verification is not an AGX re-run; the 1015
  camera/reference images differ.
- The full annotation/QA run is external evidence, not part of this
  repository's tests; the 1015 corpus is not copied into git.
- 2026-12-04 real-data smoke: 1015 ep0 annotated on all three cameras with the
  5090 `jcr-mmr-002act312` env (torch 2.11 / ultralytics 8.4.193). `front` 586 frames /
  4,593 boxes (2,676 kept, 0 duplicate kept); each wrist 63 frames (close-event
  window). `annot assemble` writes 5,150 boxes to `detections.parquet`;
  `annot qa` flags ep0 `WRIST_UNVERIFIED`; the audit exits 0 and reports B1
  `1/41 ep`, B2 `1/20` left-arm eps, B4 fail (wrist covers only ep0), B5 pass
  (586 jsonl = 586 parquet front frames), B6 pass (`qa_report.json` exists),
  B7/B8 pass. The evidence (3 JSONLs, parquet, QA report, 34 KB audit JSON) is
  project-workspace only (`phase1-piperx-absorb/verify-a1/jcr_mmr_002_annot_smoke/`),
  not distributed.
- The audit skips the start/temporal sections when a partial run has no complete
  window, and the readiness labels use the dataset's episode/arm counts (the
  1012 constants 63 ep / 31 left-arm eps are no longer hardcoded).

## 5. Boundaries

- No weights, datasets, reference images or site credentials are landed.
- The `jcheng-dataset annot` subcommands are wired; the modules remain runnable
  with `python -m`. The audit command is read-only and does not run a detector.
- No robot access; no motion.

## 6. QA v2 semantics (2026-12-04)

The QA verdict no longer treats every end-window shelf disappearance as a pick:

- Other brands count as ambiguous only when their disappearance has a timed,
  continuous >=15-frame end and that time falls inside `drop_match_tol_s` of
  the close event. End-window absence alone is occlusion by the arm.
- The task brand's front drop times are recorded as `drop_times_s` and
  `drop_time_in_tol` (diagnostic). They no longer veto a wrist-confirmed pick.
- The wrist is the direct check: YOLO `det_conf >= wrist_check_conf` -> OK
  (per-brand `wrist_check_conf_by_brand`; glass/fanta use 0.2);
  `[wrist_advisory_conf, threshold)` -> `WRIST_LOW_CONF` (advisory); below ->
  `WRIST_UNVERIFIED`.
- Wrist centre-crop fallback (`wrist_center_check`, default true): decode the
  close-event wrist frame, crop the centre (x 0.20–0.80, y 0.30–1.00) and
  classify it with the existing DINOv2 brand refs. The held bottle dominates
  the centre; a task-brand hit is OK. It is a fallback when YOLO has no target
  box/low confidence, not an override for a label mismatch.
- Full 1015 re-run: **`OK 41 / 0 flags`**. YOLO-only was 36 OK / 5 unverified
  (ep1/2/3/4/12, target conf 0.0); the centre-crop fallback verifies all five
  (glass/fanta, margin 0.084–0.25). A single close-frame centre crop
  classified 41/41 correctly against the task label; the 31-frame-per-episode
  experiment had leave-one-episode-out 1.0 on the 36 OK episodes and 5/5 on the
  held-out five.
- Close-up reference and low-conf experiments (rejected): fanta crops raise
  ep13 0.202→0.646 but flip the three glass episodes to 0.000; glass crops do
  not help; a `conf=0.05` wrist pass finds target boxes for all five but three
  are 1.2–1.4k px fragments / colour fallback. The centre-crop check is the
  adopted wrist-specific verification.
- No `LABEL_MISMATCH`/`NOT_PICKED`/`AMBIGUOUS_MULTI` in 41 episodes. The 1012
  93.7% wrist figure is not directly comparable (different camera/refs, no AGX
  re-run).
