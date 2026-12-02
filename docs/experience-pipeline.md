# Historical experience pipeline

> Status: **reusable offline library, v0.3.0**. ROS-free and hardware-free.
> It reads existing native datasets, never writes into them, never loads a
> policy, never publishes and never registers an executable skill.

## Why

The HXM-20261202 run produced useful analyses as one-off scripts. This module
keeps the parts that generalise, composed on top of the existing
`NativeDatasetReader` and validator rather than re-implementing import,
validation or dataset writing.

## API

```python
from jcheng_learning.experience import (
    audit_dataset, motion_statistics, segment_episode, episode_features,
    flag_anomalies, discover_candidates, build_regression_corpus,
    resample_for_stream, ExperimentRegistry, artifact_manifest,
)
```

| capability | entry point | notes |
|---|---|---|
| asset audit | `audit_dataset(root)` | counts, truth, licence, cameras, per-episode task/outcome |
| motion statistics | `motion_statistics(episodes)` | per-dim action/state quantiles + velocity/accel/jerk |
| segmentation | `segment_episode(episode)` | deterministic rest/motion baseline; no hidden dependency |
| anomaly features | `episode_features` / `flag_anomalies` | robust z-score; explanatory, not a verdict |
| candidate primitives | `discover_candidates(episodes, segments, k=8)` | optional scikit-learn; **candidate-only** |
| regression corpus | `build_regression_corpus(reader, out, selection=...)` | manifest + action hashes; never copies data |
| stream resampling | `resample_for_stream(action, max_step_rad=0.08)` | respects the runtime step bound; time-scales rather than relaxing it |
| experiment registry | `ExperimentRegistry` | fixed status vocabulary, JSON persistence |
| artifact manifest | `artifact_manifest(root)` | SHA-256 per file |

## Truth rules

1. `state.truth=commanded` is preserved. Statistics are derived from the
   recorded command target, not from a measured joint state.
2. `flag_anomalies` explains; it does not delete or rewrite an episode.
3. `discover_candidates` returns `status: candidate` only. There is no
   production execution registry and no task-success label.
4. `resample_for_stream` treats `max_step_rad` as a fixed input. It never
   raises the bound; it raises the rate or slows the motion and reports
   `time_scale`.

## Optional dependency

Candidate clustering needs scikit-learn:

```bash
python3 -m pip install -e '.[experience]'
```

Without it, `discover_candidates` raises `ExperienceDependencyError` with an
install hint; the rest of the pipeline is numpy-only.

## Non-goals

- No import, validation or dataset writing (use the existing modules).
- No image materialisation.
- No policy training or inference.
- No device, DDS, ROS or motion.
- No contract change.
