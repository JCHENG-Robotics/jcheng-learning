# JCR-MMR-002 inference metrics

`jcheng_learning.inference.jcr-mmr-002_metrics` is a bounded, in-memory window of JCR-MMR-002
inference attempts, ported from B3 `lerobot-jcr-mmr-002` `robots/jcr-mmr-002/metrics.py`. It
imports only the standard library and never starts a policy or a device.

```python
from jcheng_learning.inference.jcr-mmr-002_metrics import (
    JCR-MMR-002InferenceMetrics,
    JCR-MMR-002InferenceSample,
)

metrics = JCR-MMR-002InferenceMetrics(max_samples=1000)
metrics.record(JCR-MMR-002InferenceSample(
    observation_id=7,
    sequence_id=11,
    accepted=True,
    observation_age_s=0.08,
    media_skew_s=0.01,
    bridge_s=0.05,
    media_s=0.02,
    prediction_s=0.19,
    submit_s=0.03,
    total_s=0.38,
))
metrics.record_not_ready()          # controller poll was not ready
metrics.record_failure("lease")     # stable stage label
metrics.summary()
```

`summary()` returns counts (`count`, `accepted`, `rejected`, `rejection_rate`),
`not_ready_polls`, `failures`, per-field `p50`/`p95`/`p99` (nearest rank), and
`max_media_skew_s` / `max_observation_age_s` when samples exist. Insertion
order is preserved and `max_samples` bounds the window. The window is owned by
an operator or benchmark process: these numbers are not qualification evidence
without the checkpoint and deployment identity that produced them.
