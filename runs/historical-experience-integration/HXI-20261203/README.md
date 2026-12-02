# HXI-20261203 — Historical Experience Integration 01

Offline, local-only integration of the K27 historical-experience work. No real
robot, no DDS, no external upload.

## Start here

- [INTEGRATION_REPORT.md](INTEGRATION_REPORT.md)
- [HXM_EVIDENCE_REVIEW.md](HXM_EVIDENCE_REVIEW.md)
- [OPS_REVIEW.md](OPS_REVIEW.md)
- [EXPERIMENT_LEADERBOARD.md](EXPERIMENT_LEADERBOARD.md)
- [ADOPTION_MATRIX.json](ADOPTION_MATRIX.json)
- [REMEDIATION_REGISTRY.json](REMEDIATION_REGISTRY.json)
- [E02_RESIDUAL_ACTION_REPORT.md](E02_RESIDUAL_ACTION_REPORT.md)
- [E03_VISUAL_POLICY_REPORT.md](E03_VISUAL_POLICY_REPORT.md)
- [CROSS_EMBODIMENT_REPORT.md](CROSS_EMBODIMENT_REPORT.md)
- [NEXT_ACTIONS.md](NEXT_ACTIONS.md)
- [dashboard.html](dashboard.html)

## PRs opened (independent review, no auto-merge)

- `jcheng-system` #139 — F5-05 rate-limited stream terminal (confirmed defect).
- `jcheng-ops` #28 — HXM review + debt candidates.
- `jcheng-research` #31 — research report.
- `jcheng-benchmark` #8 — K27 action-error suite proposal.
- `jcheng-learning` — experience pipeline + this run (PR opened with this branch).

## Truth boundary

`state` is a teleop command cache. No physical accuracy, dynamics or
task-success claim is made. Raw data and checkpoints stay outside the repository.
