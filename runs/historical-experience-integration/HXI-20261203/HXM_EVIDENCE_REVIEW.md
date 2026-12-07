# HXM-20261202 — independent evidence review

> Scope: re-derive the HXM-20261202 claims from the raw exports and rerun the
> critical reproductions. The prior report was **not** used as an acceptance
> source. All checks are offline; no real robot, no DDS, no external upload.

## Verdict

**Accepted with documented limitations.** The corpus counts, video coverage,
truth class, primitive stability, CV baseline, ACT split, runtime findings and
IK calibration/held-out separation re-verify. One artifact-packaging defect was
found and fixed (EV-01). The ACT evaluation is too sparse and underfit to support
a visual-contribution claim; that is a limitation, not a data-integrity failure.

## 1. Checks

| check | result | evidence |
|---|---|---|
| 978 episodes | **PASS** | raw parquet recount after one startup-frame drop per episode |
| 565,253 frames | **PASS** | same recount; 8/8 datasets |
| all 155 video files decodable | **PASS** | PyAV header + first-frame decode, 0 failures |
| video frame counts match episode metadata | **PASS** | per-file sum vs `meta/episodes` |
| `state.truth=commanded` | **PASS** | native manifest + provenance |
| owner-authorized, no redistribution | **PASS** | provenance licence block |
| CV baseline reproduced | **PASS** | independent recompute: h8 **0.017745** vs reported 0.01774 |
| primitive stability | **PASS** | 10 KMeans seeds ARI mean **0.871**, min **0.815**, split-half **0.786** |
| ACT train/eval separation | **PASS** | checkpoint config: train 0–39, in-dist 40–49, cross 0902 0–9; no overlap |
| runtime F5-01…F5-05 | **PASS** | independent MockStack reproduction |
| IK calibration/held-out separation | **PASS** | calibration ep 0; held-out eps 1–6 |
| artifact manifest hashes | **PASS after fix** | see EV-01 |

## 2. How the checks were performed

- **Corpus recount:** read every raw `data/chunk-*/*.parquet`, counted rows per
  episode, dropped exactly one startup frame per episode, applied the documented
  `0815` episode 17–116 selection, and compared the total.
- **Video:** opened all 155 MP4s, checked header frame count and duration against
  the per-file episode mapping, decoded the first frame and asserted 480×640×3.
- **CV baseline:** rebuilt the 0826 test windows from the canonical cache with
  H=10, C=8, stride 1; applied the profile envelope clip used by the benchmark;
  recomputed h1/h8. 40,000 windows.
- **Primitives:** loaded the saved segment features (10,527 × PCA-space) and
  refit KMeans with 10 independent seeds plus a 50/50 split-half fit; compared
  ARI against the saved labels.
- **ACT:** read `train_config.json` from the checkpoint and asserted the episode
  sets; inspected sample count and the state-copy/ZOH/CV baselines.
- **Runtime:** rebuilt the 16-joint test fixture independently, replayed the
  0826 episode, and reproduced START_STATE, RATE_LIMITED, soft terminal,
  duplicate-key and rewind behavior.
- **IK:** confirmed the transform-selection episode and the six evaluation
  episodes are disjoint and read the saved position metrics. The IK solver was
  **not** re-run in this review; the E04 SE(3) run adds the orientation check.
- **Artifacts:** recomputed SHA-256 for every manifest entry.

## 3. Review findings

### EV-01 — committed artifact manifest referenced three missing figures (fixed)

The first committed snapshot (5e33660) had `artifacts_manifest.json` entries for
`figures/models/{leaderboard,learning_curves,rollout_error}.png` that were absent
from git because the repository `.gitignore` has a broad `models/` rule. The data
and reports were present; the packaging was not self-consistent. Fixed in
**6d8551a** by narrowly un-ignoring `runs/**/figures/models/*.png`, excluding
`__pycache__`/`.pyc` from the manifest, and regenerating it. The review rerun
passes the hash check.

### EV-02 — CV baseline is correct but depends on envelope clipping

The reported CV h8 0.01774 reproduces only when predictions are clipped to the
JCR-MMR-002 profile envelope, as the benchmark does. Without the clip the value is
0.01828. This is not leakage; the clip is a model-output constraint applied
identically to all learned models. The report should state it explicitly.

### EV-03 — ACT evaluation is sparse and underfit

The evaluation uses 120 in-distribution and 108 cross-session samples
(stride 50) and a 2500-step, 34-episode checkpoint. There is no train/eval
episode overlap, but the sample count and training budget are too small for a
visual-contribution conclusion. HXM-E03 addresses this with a 0–179 episode
training run and explicit no-vision controls.

### EV-04 — IK result is position-only and calibration-free

The 180° yaw transform was fitted on one episode and evaluated on six disjoint
episodes, so the held-out separation is valid. The result is position-only,
model-to-model; orientation, absolute pose, gripper and the 7th joint remain
unverified. HXM-E04 adds SE(3) pose IK and reports orientation separately.

### EV-05 — runtime reproduction is on the ROS-free mock

The five findings reproduce on `MockStack`/`MockStreamingBridge`. The C++
executor and the real gateway were not exercised. F5-05 is fixed in
`jcheng-system` PR #139; the other findings remain contract/interface questions.

## 4. Data limitations that remain

- `state` is a command cache; no physical accuracy, dynamics or task-success
  claim is supported.
- No episode closes both grippers; the corpus is single-grasp, dual-motion.
- 1,508 source timestamp gaps remain in `0813-120-fix`.
- The JCR-MMR-002 unit, signs, zero offsets and cell calibration are unverified; the AR5
  identity is model-consistent only.

## 5. Artifacts

- Machine-readable review: `evidence_review.json`
- Raw recount, video table, CV recompute, primitive stability, ACT protocol,
  runtime reproduction and manifest hashes are all in that JSON.
- Fixed manifest: mining branch commit `6d8551a`.
