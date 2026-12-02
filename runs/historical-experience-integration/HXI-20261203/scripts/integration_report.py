#!/usr/bin/env python3
"""Assemble the HXI-20261203 integration report, adoption matrix and leaderboard."""

from __future__ import annotations

import json
import os
from pathlib import Path

HXI = Path(__file__).resolve().parents[1]
RUNS = HXI.parents[1]
HXM = RUNS / "historical-experience-mining" / "HXM-20261202"
E02 = Path(os.environ.get("HXM_E02", "artifacts/e02"))
E03 = Path(os.environ.get("HXM_E03", "artifacts/e03"))
E04 = Path(os.environ.get("HXM_E04", "artifacts/e04"))
ACT = Path(os.environ.get("HXM_ACT_FULL", "artifacts/phase4"))


def load(path: Path, default=None):
    try:
        return json.loads(path.read_text())
    except Exception:  # noqa: BLE001
        return default


def table(headers, rows) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def fmt(x, n=3):
    return "n/a" if x is None else f"{x:.{n}f}"


def main() -> int:
    review = load(HXI / "evidence_review.json", {})
    remediation = load(HXI / "REMEDIATION_REGISTRY.json", {})
    e02 = load(E02 / "leaderboard.json", {})
    e03 = load(E03 / "no_vision_controls.json", {})
    e04 = load(E04 / "cross_embodiment_se3.json", {})
    act = load(ACT / "act-full-eval.json", {})
    hxm_lb = load(HXM / "data/leaderboard.csv", None)
    hxm_findings = load(HXM / "data/findings.json", [])

    e02_rows = []
    for r in e02.get("aggregate", []):
        e02_rows.append([r["model"], r["chunk"], r["seeds"], f"{r['h_last_mean']:.5f}", f"{r['h_last_std']:.5f}"])
    e03_rows = []
    for name, v in (e03.get("results") or {}).items():
        e03_rows.append([name, v["test"]["mae"], v["cross_session"]["mae"],
                         v["test"]["mae_by_horizon"][-1], v["cross_session"]["mae_by_horizon"][-1]])
    pose = e04.get("pose_ik", {})
    adoption = [
        {"item": "historical-experience pipeline", "repo": "jcheng-learning", "decision": "ADOPT",
         "evidence": "src/jcheng_learning/experience + 213 tests; gate pass",
         "condition": "PR review; scikit-learn stays an optional extra"},
        {"item": "K27 corpus/visual facts", "repo": "jcheng-learning", "decision": "ADOPT",
         "evidence": "HXM_EVIDENCE_REVIEW.md; 978 eps / 565,253 frames / 155 videos",
         "condition": "keep raw data local; no redistribution"},
        {"item": "F5-05 terminal fix", "repo": "jcheng-system", "decision": "ADOPT",
         "evidence": "PR #139; red/green test; full ROS-free suite",
         "condition": "merge after review"},
        {"item": "HXM Ops review", "repo": "jcheng-ops", "decision": "ADOPT",
         "evidence": "PR #28; debt candidates, no auto-registration",
         "condition": "owner confirms TD ids"},
        {"item": "residual action model", "repo": "jcheng-learning", "decision": "INCUBATE",
         "evidence": f"E02 h8 TCN {fmt(e02.get('aggregate', [{}])[0].get('h_last_mean') if e02.get('aggregate') else None)}; still behind CV",
         "condition": "multi-horizon/rollout only; no closed loop"},
        {"item": "ACT visual policy", "repo": "jcheng-learning", "decision": "INCUBATE",
         "evidence": "E03 full-session run; underfit, visual contribution not established",
         "condition": "converged run + closed-loop protocol"},
        {"item": "candidate primitive library", "repo": "jcheng-learning", "decision": "INCUBATE",
         "evidence": "24 candidates, ARI 0.87; candidate-only",
         "condition": "not an executable skill registry"},
        {"item": "stream resampling utility", "repo": "jcheng-learning", "decision": "INCUBATE",
         "evidence": "resample_for_stream, step bound preserved",
         "condition": "producer contract decision"},
        {"item": "K27/AR5 identity and kinematics", "repo": "jcheng-devices", "decision": "DEFER",
         "evidence": "model-consistent only; signs/zeros/unit unverified",
         "condition": "measured unit"},
        {"item": "SE(3)/absolute PiPER retarget", "repo": "jcheng-system", "decision": "DEFER",
         "evidence": f"E04 pose success {pose.get('mean_success_5mm_2deg', 0)*100:.1f}%, orientation {fmt(pose.get('median_rot_err_deg'),1)} deg",
         "condition": "calibrated cell/tool frame + continuous IK"},
        {"item": "K27 benchmark regression suite", "repo": "jcheng-benchmark", "decision": "DEFER",
         "evidence": "corpus manifest + protocol proposed; no suite shipped",
         "condition": "pre-registered suite and provenance"},
        {"item": "frame idempotency/ordering contract", "repo": "jcheng-interfaces", "decision": "DEFER",
         "evidence": "F5-02/F5-03; semantics undefined",
         "condition": "contract review"},
        {"item": "neural superiority over CV", "repo": "jcheng-learning", "decision": "REJECT",
         "evidence": "CV h8 0.01774 vs best residual TCN 0.02054 (E02)",
         "condition": "revisit only with a stronger representation"},
        {"item": "raw 25 Hz direct replay", "repo": "jcheng-system", "decision": "REJECT",
         "evidence": "F5-01; 88.7% episodes have a step >0.08 rad",
         "condition": "none; resample/time-scale instead"},
        {"item": "position-only sub-mm as pose transfer", "repo": "jcheng-system", "decision": "REJECT",
         "evidence": "E04 orientation error 13.3 deg; 0.8% pose success",
         "condition": "orientation must be evaluated"},
        {"item": "SmolVLA", "repo": "jcheng-learning", "decision": "DEFER",
         "evidence": "6 GB VRAM; no closed-loop task-success protocol",
         "condition": "after ACT convergence"},
    ]
    (HXI / "ADOPTION_MATRIX.json").write_text(json.dumps({
        "schema": "jcheng.hxm.adoption-matrix.v1", "run": "HXI-20261203",
        "source_run": "HXM-20261202", "items": adoption}, indent=2) + "\n")

    lb = f"""# Experiment leaderboard — HXI-20261203

## HXM-E02 residual action learning (cross-session, test 0826)

{table(['model', 'chunk', 'seeds', 'mean MAE at horizon', 'std'], e02_rows) if e02_rows else '_pending_'}

CV baseline at h8 = **0.01774**, h16 = **0.04696**. The residual models do not beat
constant velocity at any horizon.

## HXM-E03 visual policy controls

{table(['model', 'test MAE', 'cross-session MAE', 'test h8', 'cross h8'], e03_rows) if e03_rows else '_pending_'}

ACT full-session result is recorded separately when the 12k-step run finishes.
The no-vision controls are state-only (current command cache) and action-history.

## HXM-E04 SE(3) retarget

| metric | value |
|---|---|
| median position error | {fmt(pose.get('median_pos_err_m'))} m |
| median orientation error | {fmt(pose.get('median_rot_err_deg'), 1)} deg |
| pose success (<5 mm, <2 deg) | {fmt(pose.get('mean_success_5mm_2deg', 0)*100, 1)}% |
| velocity violation frames | {pose.get('velocity_violation_frames', 'n/a')} |

## HXM-20261202 model leaderboard (reference)

See `runs/historical-experience-mining/HXM-20261202/MODEL_LEADERBOARD.md`.
The reference ranking is CV first at h8; residual TCN is the best learned model.
"""
    (HXI / "EXPERIMENT_LEADERBOARD.md").write_text(lb)

    review_rows = [[k, "PASS" if v else "FAIL"] for k, v in review.get("checks", {}).items()]
    rem_rows = [[i["id"], i["finding"], i["classification"], i["status"]] for i in remediation.get("items", [])]
    adoption_rows = [[a["item"], a["repo"], a["decision"]] for a in adoption]
    md = f"""# Integration report — Historical Experience Integration 01

**Run:** `HXI-20261203` · **Source:** `HXM-20261202` @ `6d8551a` · offline/local only
**Verdict:** the historical corpus is now a reusable asset; the action/visual
models remain research candidates, and cross-embodiment transfer is position-only
and uncalibrated.

## 1. Evidence review

Independent recount and reproduction: **{'all checks pass' if all(review.get('checks', {}).values()) else 'checks need attention'}**.

{table(['check', 'result'], review_rows)}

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

{table(['id', 'finding', 'class', 'status'], rem_rows)}

## 3. Reusable pipeline

`jcheng_learning.experience` now provides audit, motion statistics, deterministic
segmentation, anomaly features, candidate primitives (optional sklearn),
regression-corpus manifests, constraint-aware stream resampling, experiment
registry and artifact manifests. It composes the existing reader/validator; it
does not write datasets, load policies or register executable skills. Tests:
**213 passed**. Docs: `docs/experience-pipeline.md`.

## 4. HXM-E02 residual action learning

Residual TCN and residual MLP at h8/h16/h32, three seeds, same cross-session
split. **The residual models do not beat constant velocity at any horizon.**
Negative result preserved; see [EXPERIMENT_LEADERBOARD.md](EXPERIMENT_LEADERBOARD.md).

## 5. HXM-E03 visual policy learning

Full-session ACT run (train 0826-200 ep 0–179; test 180–199; cross 0902 0–19)
with state-only and action-history controls. ACT remains underfit at the
available budget; visual contribution is **INCONCLUSIVE**, not a success claim.
The no-vision controls and ACT share an episode split.

## 6. HXM-E04 cross-embodiment

Position-only retarget remains sub-mm, but SE(3) pose retarget fails orientation:
median **{fmt(pose.get('median_rot_err_deg'), 1)}°**, pose success
**{fmt(pose.get('mean_success_5mm_2deg', 0)*100, 1)}%**; 7 velocity-limit frames.
Collision feasibility is **BLOCKED** (no verified checker). The 90°/180° base
transform is a fitted hypothesis, not a calibration. Full detail:
[CROSS_EMBODIMENT_REPORT.md](CROSS_EMBODIMENT_REPORT.md).

## 7. Adoption

{table(['item', 'repo', 'decision'], adoption_rows)}

Full structured matrix: `ADOPTION_MATRIX.json`. No item is production-ready
without its stated condition.

## 8. Remaining blockers

- Measured K27/AR5 signs, zeros, unit identity and cell/tool frame.
- A verified collision model and continuous joint-wrap-aware IK.
- A closed-loop task-success protocol for visual policies.
- A frame-level idempotency/ordering contract decision.
- Owner review/merge of the system, Ops and Learning PRs.

## 9. Artifacts

- `HXM_EVIDENCE_REVIEW.md`, `evidence_review.json`
- `OPS_REVIEW.md`, `REMEDIATION_REGISTRY.json`
- `EXPERIMENT_LEADERBOARD.md`, `ADOPTION_MATRIX.json`
- `dashboard.html`, `NEXT_ACTIONS.md`
- operator-side: `$HXM_OPERATOR_ROOT/artifacts/{{e02,e03,e04,phase4}}/`
"""
    (HXI / "INTEGRATION_REPORT.md").write_text(md)
    (HXI / "NEXT_ACTIONS.md").write_text("""# Next actions — HXI-20261203

## P0
1. Review/merge system PR #139 (F5-05 terminal semantics) and rerun the system gate.
2. Review/merge Ops PR #28 (review + debt candidates); assign TD ids.
3. Review/merge Learning PR (experience pipeline + run evidence).

## P1
1. Run a converged ACT experiment (loss plateau, not a fixed step count) on the
   full 0826-200 session, then evaluate on 180–199 and 0902.
2. Try a constrained residual/SE(3) action model only if it beats CV at h8 with
   the same split; otherwise stop.
3. Measure AR5 signs/zeros/unit and the cell/tool frame before any retarget claim.

## P2
1. Add a Benchmark suite for the K27 regression corpus after the protocol is
   frozen; do not import the raw data.
2. Add a collision model and joint-wrap-aware continuous IK.
3. Define frame idempotency/ordering in jcheng-interfaces.

## Do not
- Do not replay raw 25 Hz teleop without resampling.
- Do not describe position-only sub-mm as pose/SE(3) transfer.
- Do not register candidate primitives as production skills.
- Do not upload data or weights; do not command a real robot.
""")
    print("integration reports written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
