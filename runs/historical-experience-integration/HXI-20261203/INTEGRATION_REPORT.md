# Integration report — Historical Experience Integration 01

**Run:** `HXI-20261203` · **Source:** `HXM-20261202` @ `6d8551a` · offline/local only
**Verdict:** the historical corpus is now a reusable asset; the action/visual
models remain research candidates, and cross-embodiment transfer is position-only
and uncalibrated.

## 1. Evidence review

Independent recount and reproduction: **all checks pass**.

| check | result |
|---|---|
| episode_count_978 | PASS |
| frame_count_565253 | PASS |
| video_all_decodable | PASS |
| video_frames_match_metadata | PASS |
| truth_commanded | PASS |
| license_owner_authorized_no_redistribution | PASS |
| cv_baseline_reproduced | PASS |
| primitive_stability_high | PASS |
| act_no_train_eval_overlap | PASS |
| runtime_findings_reproduced | PASS |
| ik_calibration_heldout_disjoint | PASS |
| manifest_hashes_valid | PASS |

The review found one packaging defect (EV-01, missing action-model figures due to
the `models/` ignore rule), fixed in learning `6d8551a`; and two limitations
(EV-02 CV requires the envelope clip; EV-03 ACT is sparse/underfit). No data
integrity rejection. Full detail: [HXM_EVIDENCE_REVIEW.md](HXM_EVIDENCE_REVIEW.md).

## 2. Engineering remediation

Independent Ops triage: **one confirmed runtime defect** (F5-05, rate-limited
stream frame soft / `finish()` COMPLETED), fixed in
[jcheng-system PR #139](https://github.com/JCHENG-Robotics/jcheng-system/pull/139)
with a red/green test. F5-04, F5-02, F5-03 are interface/documentation items, not
confirmed defects. F5-01 is a producer/protocol incompatibility, mitigated by
`resample_for_stream`; the 0.08 rad rule is unchanged. F5-06 is an evidence
packaging defect, fixed. Ops review PR:
[jcheng-ops #28](https://github.com/JCHENG-Robotics/jcheng-ops/pull/28).

| id | finding | class | status |
|---|---|---|---|
| HXM-RE-01 | F5-05 | software_defect | Verification |
| HXM-RE-02 | F5-04 | interface_semantics_documentation | Needs Review |
| HXM-RE-03 | F5-02 | interface_semantics_unclear | Needs Review |
| HXM-RE-04 | F5-03 | interface_semantics_unclear | Needs Review |
| HXM-RE-05 | F5-01 | data_execution_protocol_incompatibility | Planned |
| HXM-RE-06 | F5-06 | evidence_packaging_defect | Verification |

## 3. Reusable pipeline

`jcheng_learning.experience` now provides audit, motion statistics, deterministic
segmentation, anomaly features, candidate primitives (optional sklearn),
regression-corpus manifests, constraint-aware stream resampling, experiment
registry and artifact manifests. It composes the existing reader/validator; it
does not write datasets, load policies or register executable skills. Tests:
**213 passed**. Docs: `docs/experience-pipeline.md`.

## 4. HXM-E02 residual action learning

Residual TCN and residual MLP at h8/h16/h32, three seeds, same cross-session
split. The models lose at h8/h16; the c32 TCN wins **teacher-forced** h32
(0.0987 vs CV 0.1146), but its autoregressive rollout is worse. This is a narrow
horizon-specific result, not a robust neural advantage. Negative evidence is
preserved; see [EXPERIMENT_LEADERBOARD.md](EXPERIMENT_LEADERBOARD.md).

## 5. HXM-E03 visual policy learning

Extended ACT run (train 0826-200 ep 0–179; test 180–199; cross 0902 0–19)
with state-only and action-history controls; stopped at the 3,000-step checkpoint. The 3,000-step checkpoint reaches
0.0631 in-distribution / 0.0605 cross-session, worse than state-copy
(0.0258/0.0239), ZOH (0.0027/0.0021) and CV (0.0010/0.0009). The run is not
converged; visual contribution is **INCONCLUSIVE**, not a success claim.

## 6. HXM-E04 cross-embodiment

Position-only retarget remains sub-mm, but SE(3) pose retarget fails orientation:
median **13.3°**, pose success
**0.8%**; 7 velocity-limit frames.
Collision feasibility is **BLOCKED** (no verified checker). The 90°/180° base
transform is a fitted hypothesis, not a calibration. Full detail:
[CROSS_EMBODIMENT_REPORT.md](CROSS_EMBODIMENT_REPORT.md).

## 7. Adoption

| item | repo | decision |
|---|---|---|
| historical-experience pipeline | jcheng-learning | ADOPT |
| JCR-MMR-002 corpus/visual facts | jcheng-learning | ADOPT |
| F5-05 terminal fix | jcheng-system | ADOPT |
| HXM Ops review | jcheng-ops | ADOPT |
| residual action model | jcheng-learning | INCUBATE |
| ACT visual policy | jcheng-learning | INCUBATE |
| candidate primitive library | jcheng-learning | INCUBATE |
| stream resampling utility | jcheng-learning | INCUBATE |
| JCR-MMR-002/AR5 identity and kinematics | jcheng-devices | DEFER |
| SE(3)/absolute PiPER retarget | jcheng-system | DEFER |
| JCR-MMR-002 benchmark regression suite | jcheng-benchmark | DEFER |
| frame idempotency/ordering contract | jcheng-interfaces | DEFER |
| neural superiority over CV | jcheng-learning | REJECT |
| raw 25 Hz direct replay | jcheng-system | REJECT |
| position-only sub-mm as pose transfer | jcheng-system | REJECT |
| SmolVLA | jcheng-learning | DEFER |

Full structured matrix: `ADOPTION_MATRIX.json`. No item is production-ready
without its stated condition.

## 8. Remaining blockers

- Measured JCR-MMR-002/AR5 signs, zeros, unit identity and cell/tool frame.
- A verified collision model and continuous joint-wrap-aware IK.
- A closed-loop task-success protocol for visual policies.
- A frame-level idempotency/ordering contract decision.
- Owner review/merge of the system, Ops and Learning PRs.

## 9. Artifacts

- `HXM_EVIDENCE_REVIEW.md`, `evidence_review.json`
- `OPS_REVIEW.md`, `REMEDIATION_REGISTRY.json`
- `EXPERIMENT_LEADERBOARD.md`, `ADOPTION_MATRIX.json`
- `dashboard.html`, `NEXT_ACTIONS.md`
- operator-side: `$HXM_OPERATOR_ROOT/artifacts/{e02,e03,e04,phase4}/`
