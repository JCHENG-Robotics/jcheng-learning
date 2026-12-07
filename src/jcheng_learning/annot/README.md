# JCR-MMR-002 offline bottle annotation / QA

Optional `annot` extra absorbed from the 5090 `JCR-MMR-002-Agent` tree
(`jcr_mmr_002_agent/offline_annot/`). It annotates the JCR-MMR-002 shelf datasets with a
two-stage bottle detector and QAs each demonstration.

- `common.py` — LeRobot v3 metadata/frames, gripper-close events, task→brand.
- `detector.py` — two-stage YOLO-World + DINOv2/HSV detector (heavy imports;
  requires the `annot` extra).
- `annotate.py` — per-camera JSONL annotation with resume and wrist windows.
- `assemble.py` — JSONL → `detections.parquet` (one row per box).
- `qa.py` — per-episode QA: shelf inventory, lift time, wrist brand, ambiguity.
  QA v2 (2026-12-04): other-brand ambiguity requires a timed in-tolerance
  disappearance; the front drop time is a diagnostic; the wrist uses a
  per-brand `wrist_check_conf_by_brand` (glass/fanta 0.2), with
  `[wrist_advisory_conf, threshold)` as `WRIST_LOW_CONF` (advisory), plus a
  centre-crop DINOv2 fallback (`wrist_center_check`) when YOLO has no box.
  Close-up reference crops and a low-conf wrist pass were evaluated and
  rejected.
- `verdict.py` — pure verdict table for `qa.py` (no heavy imports).
- `audit.py` — read-only audit of the annotation run (no detector/torch).
- `config/jcr_mmr_002_bottle_owner-teleop.yaml` — the 1015 profile; paths from the environment.

```bash
pip install -e '.[annot]'
export JCR_MMR_002_DATASET_ROOT=/path/to/1015
export JCR_MMR_002_AGENT_ROOT=/path/to/JCR-MMR-002-Agent
export JCR_MMR_002_ANNOT_OUT=/path/to/out

python -m jcheng_learning.annot.annotate --camera front
python -m jcheng_learning.annot.annotate --camera wrist_left --only-episodes 0,3
python -m jcheng_learning.annot.assemble
python -m jcheng_learning.annot.qa

# same entry points through the dataset CLI (lazy imports)
jcheng-dataset annot annotate --camera front
jcheng-dataset annot assemble
jcheng-dataset annot qa
jcheng-dataset annot audit --json out/audit.json
```

`annot audit` is the read-only audit port (metadata + action stream +
annotation outputs); it never loads a detector or torch.

Licence/dataset: Ultralytics YOLO-World is **AGPL-3.0** (code and weights); the
extra is optional/non-default, no weights or reference images are in git. The
OwnerTeleop `1015` corpus is internal-only (consent not recorded, redistribution
none). See `docs/m4/01-OFFLINE-ANNOT.md` and `LICENSE-REVIEW.md`.
