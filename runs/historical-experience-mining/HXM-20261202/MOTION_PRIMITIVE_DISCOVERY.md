# Motion primitive discovery — candidate library

> Status: **candidate only**. Nothing here is registered as an executable
> production skill. Labels are evidence-tagged, not task-success claims.

## 1. Method

| choice | selected | comparison |
|---|---|---|
| segmentation | PELT `l2`, pen=15, min_size=10 (0.4 s) + gripper-event boundaries | PELT `rbf` under-segments; rest-threshold segmentation fails because only 9% of frames are at rest; fixed windows ignore events |
| penalty calibration | median 7.5 segments at pen=20, 10.5 at pen=10 | pen=15 gives ~8–11 segments/episode with median 1.8 s |
| clustering | **KMeans k=24** | HDBSCAN found 6 clusters with 73% noise and negative silhouette; KMeans silhouette 0.165 but stability ARI 0.859 (min 0.815) |
| embedding | PCA-32 whitened segment features | UMAP trustworthiness 0.968 vs PCA 0.747; UMAP only for the 2-D view |

Result: **10,527 segments / 24 clusters**,
**438.6 segments per episode**, median duration 1.8 s.

## 2. Candidate primitives (top 14 by frequency)

| ID | instances | freq | mean dur | arm | gripper | semantic tag (low confidence) | direction consistency | representative |
|---|---|---|---|---|---|---|---|---|
| MP-001 | 1240 | 11.8% | 3.79 | right | static | free-space transport-like (no gripper event, sustained travel) | 0.71 | jcr-mmr-002-20260827-0831-cumulative-226/ep_0035@15.00-17.48 |
| MP-002 | 1087 | 10.3% | 0.49 | left | open | release-like (gripper opens with little arm travel) | 0.95 | jcr-mmr-002-20260819-0826-cumulative-181/ep_0088@6.92-7.32 |
| MP-003 | 1077 | 10.2% | 0.48 | right | close | grasp-like (gripper closes with little arm travel) | 0.96 | jcr-mmr-002-20260827-0828-bewtr-200/ep_0080@13.36-13.80 |
| MP-004 | 914 | 8.7% | 1.47 | both | static | free-space transport-like (no gripper event, sustained travel) | 0.61 | jcr-mmr-002-20260827-0831-cumulative-226/ep_0064@0.00-1.60 |
| MP-005 | 767 | 7.3% | 2.21 | right | close | - | 0.70 | jcr-mmr-002-20260827-0828-bewtr-200/ep_0154@14.68-17.00 |
| MP-006 | 614 | 5.8% | 3.93 | right | open | - | 0.71 | jcr-mmr-002-20260827-0831-cumulative-226/ep_0168@8.28-12.04 |
| MP-007 | 599 | 5.7% | 1.75 | both | static | free-space transport-like (no gripper event, sustained travel) | 0.77 | jcr-mmr-002-20260812-dualarm-123/ep_0016@2.20-4.40 |
| MP-008 | 430 | 4.1% | 2.86 | left | static | free-space transport-like (no gripper event, sustained travel) | 0.47 | jcr-mmr-002-20260827-0828-bewtr-200/ep_0048@18.80-21.48 |
| MP-009 | 346 | 3.3% | 1.92 | both | static | free-space transport-like (no gripper event, sustained travel) | 0.72 | jcr-mmr-002-20260812-dualarm-123/ep_0106@32.80-33.40 |
| MP-010 | 324 | 3.1% | 3.86 | right | open | - | 0.63 | jcr-mmr-002-20260827-0828-bewtr-200/ep_0151@11.00-15.32 |
| MP-011 | 321 | 3.0% | 0.57 | right | open | release-like (gripper opens with little arm travel) | 0.88 | jcr-mmr-002-20260815-dualarm-117/ep_0039@19.48-19.92 |
| MP-012 | 301 | 2.9% | 2.10 | right | static | free-space transport-like (no gripper event, sustained travel) | 0.61 | jcr-mmr-002-20260819-0826-cumulative-181/ep_0011@12.20-14.20 |
| MP-013 | 291 | 2.8% | 4.92 | right | open | - | 0.62 | jcr-mmr-002-20260827-0831-cumulative-226/ep_0153@4.40-9.36 |
| MP-014 | 285 | 2.7% | 0.48 | both | close | grasp-like (gripper closes with little arm travel) | 0.95 | jcr-mmr-002-20260812-dualarm-123/ep_0038@21.16-21.60 |

The semantic tags are deliberately narrow: a cluster is called grasp-like only if
the gripper closes with little arm travel; release-like if it opens with little
travel; transport-like if the gripper is static and the arm travels. Everything
else stays neutral.

## 3. Transition grammar

Rows are the current primitive, columns the next one (within-episode probability):

```text
          MP-001  MP-002  MP-003  MP-004  MP-005  MP-006  MP-007  MP-008  MP-009  MP-010  MP-011  MP-012  MP-013  MP-014  MP-015  MP-016  MP-017  MP-018  MP-019  MP-020  MP-021  MP-022  MP-023  MP-024  MP-NOISE
MP-001      0.12    0.13    0.45    0.00    0.03    0.01    0.01    0.01    0.01    0.03    0.01    0.04    0.00    0.12    0.00    0.00    0.00    0.00    0.00    0.00    0.01    0.01    0.00    0.00       0.0
MP-002      0.12    0.16    0.10    0.00    0.00    0.51    0.01    0.00    0.00    0.05    0.00    0.00    0.05    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00       0.0
MP-003      0.08    0.00    0.14    0.00    0.65    0.00    0.00    0.00    0.00    0.04    0.00    0.04    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.03       0.0
MP-004      0.00    0.00    0.00    0.03    0.00    0.00    0.28    0.00    0.00    0.00    0.00    0.01    0.00    0.00    0.25    0.00    0.24    0.18    0.00    0.00    0.00    0.00    0.00    0.00       0.0
MP-005      0.00    0.00    0.00    0.01    0.01    0.00    0.11    0.01    0.01    0.00    0.00    0.20    0.00    0.00    0.00    0.26    0.00    0.00    0.00    0.25    0.00    0.14    0.00    0.00       0.0
MP-006      0.53    0.00    0.44    0.00    0.02    0.00    0.00    0.00    0.00    0.01    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00       0.0
MP-007      0.04    0.17    0.01    0.01    0.00    0.01    0.18    0.05    0.01    0.06    0.16    0.00    0.02    0.00    0.08    0.07    0.02    0.08    0.00    0.02    0.00    0.00    0.01    0.00       0.0
MP-008      0.03    0.19    0.00    0.00    0.00    0.00    0.00    0.09    0.03    0.00    0.12    0.00    0.00    0.34    0.00    0.00    0.00    0.00    0.09    0.00    0.06    0.00    0.03    0.00       0.0
MP-009      0.07    0.25    0.00    0.00    0.01    0.00    0.03    0.02    0.14    0.00    0.39    0.00    0.01    0.01    0.00    0.00    0.00    0.00    0.02    0.00    0.01    0.00    0.02    0.01       0.0
MP-010      0.44    0.39    0.00    0.00    0.00    0.03    0.00    0.01    0.00    0.01    0.08    0.00    0.00    0.04    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00       0.0
MP-011      0.33    0.00    0.00    0.00    0.01    0.00    0.00    0.00    0.02    0.17    0.22    0.00    0.00    0.23    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.01    0.00       0.0
MP-012      0.03    0.01    0.00    0.00    0.00    0.00    0.00    0.09    0.64    0.00    0.00    0.00    0.01    0.00    0.00    0.08    0.00    0.01    0.06    0.02    0.00    0.01    0.03    0.00       0.0
MP-013      0.22    0.61    0.01    0.00    0.00    0.06    0.01    0.00    0.00    0.07    0.00    0.00    0.00    0.01    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00       0.0
MP-014      0.10    0.01    0.00    0.02    0.00    0.00    0.01    0.05    0.01    0.00    0.00    0.01    0.01    0.15    0.00    0.00    0.00    0.00    0.01    0.00    0.61    0.00    0.02    0.00       0.0
MP-015      0.49    0.23    0.00    0.00    0.00    0.04    0.00    0.00    0.00    0.21    0.00    0.00    0.03    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00       0.0
MP-016      0.01    0.07    0.00    0.00    0.00    0.00    0.00    0.89    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.02    0.00    0.00    0.01    0.00    0.00       0.0
MP-017      0.06    0.05    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.05    0.00    0.00    0.82    0.00    0.00    0.00    0.00    0.02    0.00    0.00    0.00    0.00    0.00    0.00       0.0
MP-018      0.01    0.78    0.00    0.00    0.00    0.05    0.01    0.01    0.00    0.01    0.00    0.00    0.04    0.00    0.00    0.00    0.00    0.02    0.04    0.00    0.00    0.00    0.02    0.00       0.0
MP-019      0.00    0.59    0.12    0.00    0.00    0.00    0.18    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.06    0.00    0.00    0.00    0.06    0.00       0.0
MP-020      0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.16    0.01    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.65    0.00    0.00    0.00    0.16    0.00       0.0
MP-021      0.03    0.00    0.00    0.01    0.00    0.00    0.00    0.00    0.11    0.00    0.03    0.41    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.42    0.01    0.00       0.0
MP-022      0.01    0.04    0.00    0.00    0.00    0.00    0.01    0.28    0.37    0.01    0.00    0.01    0.03    0.00    0.00    0.00    0.00    0.02    0.20    0.02    0.00    0.00    0.02    0.00       0.0
MP-023      0.11    0.42    0.05    0.00    0.00    0.00    0.05    0.11    0.05    0.00    0.05    0.00    0.00    0.05    0.00    0.00    0.00    0.00    0.05    0.00    0.05    0.00    0.00    0.00       0.0
MP-024      0.67    0.00    0.00    0.00    0.00    0.00    0.33    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00       0.0
MP-NOISE    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00       0.0
```

The strongest edges are **right grasp-like MP-003 → MP-005 (0.65)**,
**MP-005 → MP-016/MP-020/MP-012 transport variants (0.20–0.26)**,
**left release MP-002 → right free-space MP-006 (0.51)**, and
**MP-004 both-arm transport → MP-007/MP-015/MP-017 (0.24–0.28)**. This is a
pick-and-transport grammar, not a set of independent clusters.

## 4. Cross-session drift

Primitive usage is not stationary:

- `MP-011`, `MP-014`, `MP-021` occur only in the early dual-arm sessions;
- `MP-015`, `MP-017`, `MP-020` are almost entirely late right-arm sessions;
- `MP-009` disappears after 0817.

A deployment cohort should re-estimate the vocabulary rather than assume the
2026-08 vocabulary transfers unchanged.

## 5. Limitations

- 16-D joint-space segments; no task frame, object identity or contact signal.
- The gripper is normalised; no force or jaw-gap semantics.
- The silhouette is low (0.165); the clusters are stable but coarse. The
  transition grammar is the stronger result.
- No closed-loop execution, no real-robot validation.

Animations: `figures/primitives/MP-001..006_animation.gif` (joint-space
trajectories, not rendered robot motion). Library:
`data/motion_primitive_library.json`; segments: `data/segments.parquet`.
