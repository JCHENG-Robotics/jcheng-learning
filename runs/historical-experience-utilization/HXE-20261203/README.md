# HXE-20261203 — Historical Experience Utilization 01

Offline, local-only validation that the merged historical-experience assets are
reusable. No real-robot motion, no DDS hardware path, no external upload.

## Start here

- [UTILIZATION_REPORT.md](UTILIZATION_REPORT.md)
- [CROSS_DATASET_VALIDATION.md](CROSS_DATASET_VALIDATION.md)
- [HISTORICAL_REGRESSION_REPORT.md](HISTORICAL_REGRESSION_REPORT.md)
- [VISUAL_CONTRIBUTION_REPORT.md](VISUAL_CONTRIBUTION_REPORT.md)
- [MAINLINE_READINESS.md](MAINLINE_READINESS.md)
- [ADOPTION_MATRIX.json](ADOPTION_MATRIX.json)
- [EXPERIMENT_REGISTRY.json](EXPERIMENT_REGISTRY.json)
- [dashboard.html](dashboard.html)
- [NEXT_ACTIONS.md](NEXT_ACTIONS.md)

## PRs

- learning #28 — this run (pipeline camera fix + evidence)
- system #140 — historical regression harness
- system #141 — PiPER jaw offset + mainline status

## Boundary

The JCR-MMR-002 state is a command cache; the PiPER dataset is measured bus-read. No
physical equivalence, task success or production-readiness claim is made. Raw
data, image caches and checkpoints stay outside the repository.
