# HXM-20261202 — Historical Experience Mining 01

Offline, local-only research run over the legacy JCR-MMR-002 dual-arm teleop corpus.
No real-robot motion, no DDS, no external upload.

## Start here

- **[OVERNIGHT_REPORT.md](OVERNIGHT_REPORT.md)** — the 15-section run report.
- **[dashboard.html](dashboard.html)** — browsable figures, tables and findings.
- **[NEXT_ACTIONS.md](NEXT_ACTIONS.md)** — prioritised follow-ups.
- **[DATASET_AUDIT.md](DATASET_AUDIT.md)** — what the data is and is not.
- **[DATASET_CARD.md](DATASET_CARD.md)** — compact dataset card.
- **[MOTION_INTELLIGENCE_REPORT.md](MOTION_INTELLIGENCE_REPORT.md)**.
- **[MOTION_PRIMITIVE_DISCOVERY.md](MOTION_PRIMITIVE_DISCOVERY.md)**.
- **[ACTION_LEARNING_REPORT.md](ACTION_LEARNING_REPORT.md)** and
  **[MODEL_LEADERBOARD.md](MODEL_LEADERBOARD.md)**.
- **[VISUAL_DATASET_RECOVERY.md](VISUAL_DATASET_RECOVERY.md)**.
- **[RUNTIME_STRESS_REPORT.md](RUNTIME_STRESS_REPORT.md)**.
- **[CROSS_EMBODIMENT_FEASIBILITY.md](CROSS_EMBODIMENT_FEASIBILITY.md)**.

## Truth boundary

`observation.state` is the legacy robot-reported **command cache**
(`state.truth=commanded`), not an independent bus read. Every kinematic,
velocity, jerk and TCP result in this run is derived from the teleop command
target. No physical accuracy, dynamics, task-success or production-readiness
claim is made.

## Layout

```
runs/historical-experience-mining/HXM-20261202/
├── OVERNIGHT_REPORT.md
├── dashboard.html
├── *.md                      # phase reports and model card
├── data/                     # structured JSON/parquet deliverables
├── figures/                  # real experiment figures
├── scripts/                  # reproducible pipeline
├── dataset_inventory.json    # root copies of the key deliverables
├── dataset_quality_report.json
├── leaderboard.csv
├── findings.json
├── experiment_registry.json
└── artifacts_manifest.json
```

Checkpoints and the derived episode cache live outside the repository under
`$HXM_OPERATOR_ROOT`; see `artifacts_manifest.json`. Raw data stayed read-only.

## Reproduction

The scripts take explicit paths. Example:

```bash
export HXM_OPERATOR_ROOT=/path/to/operator/run
export HXM_RAW_ROOT=/path/to/olddatasets/数据集备份
python scripts/build_cache.py --raw-root "$HXM_RAW_ROOT" --out "$HXM_OPERATOR_ROOT/cache/jcr-mmr-002"
python scripts/phase0_audit.py --cache "$HXM_OPERATOR_ROOT/cache/jcr-mmr-002" ...
```

See `OVERNIGHT_REPORT.md` §13 for the full command set.
