# Cross-dataset pipeline validation — Task A

> Second independent source: the authorized own-real PiPER X dataset
> `own-real-piper_x-20261129-000004`. JCR-MMR-002 is a commanded command cache; PiPER is
> a bus-read measured state. The comparison uses dimensionless,
> range-normalised features — **never raw joint vectors** — and makes no
> cross-device physical-equivalence claim.

## 1. Sources

| property | PiPER X | JCR-MMR-002 0826 |
|---|---|---|
| dataset | `own-real-piper_x-20261129-000004` | `jcr-mmr-002-20260819-0826-cumulative-181` |
| source class | own-real | own-real |
| state truth | **measured / bus_read** | **commanded / command_cache** |
| episodes / frames | 51 / 25,541 | 181 / 86,791 |
| duration | ~14.2 min | ~57.9 min |
| rate | 30 Hz | 25 Hz |
| action dims | 6 joints + metric gripper (m) | 7+1 left, 7+1 right (normalized gripper) |
| cameras | top, left_wrist | front, wrist_left, wrist_right |
| task labels | 1 (`商品整理`) | 4 object-specific shelf picks |
| licence | proprietary-owner, no redistribution | owner-authorized, no redistribution |

## 2. Pipeline run

The same `jcheng_learning.experience` API ran unchanged on both sources:

`NativeDatasetReader` → `audit_dataset` → `motion_statistics` →
`segment_episode` → `episode_features` / `flag_anomalies` →
`discover_candidates(k=8)` → `build_regression_corpus`.

| result | PiPER X | JCR-MMR-002 0826 |
|---|---|---|
| episodes / frames audited | 51 / 25,541 | 181 / 86,791 |
| segments | 974 | 3,246 |
| segments per episode | 19.1 | 17.9 |
| median segment duration | 0.333 s | 0.360 s |
| anomalies flagged | 3 | 3 |
| candidate primitives (k=8) | 8 | 8 |
| range-normalised speed p95 | 0.647 | 0.417 |
| range-normalised speed p99 | 1.478 | 0.965 |
| normalised path median | 14.30 | 20.57 |
| normalised jerk median | 0.122 | 0.081 |
| regression corpus | 5 episodes, manifest written | 5 episodes, manifest written |

PiPER X moves faster in range-normalised units and has more segments per
episode; JCR-MMR-002 has longer normalised paths and smoother motion. These are
dimensionless command/measurement statistics, not a claim that either arm is
faster or more accurate physically.

## 3. Pipeline adaptation cost

The run needed **no code change** to the reader/validator or schemas. Differences
are handled by the existing profile/manifest:

- PiPER `state.truth=measured`, `truth_source=bus_read`; JCR-MMR-002 `commanded`.
- PiPER gripper is metric (`m`, closed 0.0/open 0.1); JCR-MMR-002 is normalized 0..1.
- Camera keys differ (`top`, `left_wrist` vs `front`, `wrist_left`,
  `wrist_right`); the audit reads the manifest camera list.
- PiPER is 30 Hz, JCR-MMR-002 25 Hz; timestamps are source clocks.

One generic bug was found and fixed during validation: `audit_dataset` reported
cameras from per-episode metadata only, so it returned `{}` for both sources.
It now reads `manifest.cameras` first, with the episode metadata as fallback.
This is a repository-local Learning fix, not a new global contract.

## 4. What does not transfer

- The PiPER task label `商品整理` is generic; it cannot be compared with JCR-MMR-002's
  four object labels at the semantic level.
- PiPER has no second arm; no bimanual comparison is valid.
- PiPER's measured state and JCR-MMR-002's command cache are different evidence classes.
  No velocity, acceleration or jerk equivalence is claimed.
- The candidate primitive libraries are per-dataset candidates, not a shared
  production vocabulary.

## 5. Conclusion

**ADOPT the pipeline genericity result.** The experience pipeline is reusable on
a second, independently recorded device with different DoF, rate, gripper units,
camera keys and truth class, at zero schema cost. The remaining differences are
dataset semantics, not pipeline incompatibility.

Figures: `figures/task_a_comparison.png`, `task_a_primitives.png`,
`task_a_path.png`. Data: `data/cross_dataset_validation.json`.
