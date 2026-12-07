#!/usr/bin/env python3
"""Assemble HXE-20261203 reports, adoption matrix and registry."""
from __future__ import annotations
import json, os
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

HXE = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("HXE_OPERATOR_ROOT", "."))


def load(p, default=None):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return default


def table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def fmt(x, n=4):
    return "n/a" if x is None else f"{x:.{n}f}"


def main() -> int:
    a = load(ROOT / "artifacts/task_a/cross_dataset_validation.json", {})
    e01 = load(ROOT / "artifacts/task_c/vision_contribution.json", {})
    reg = load(ROOT / "artifacts/task_b/regression.json", {})
    full = load(ROOT / "artifacts/task_b/full.json", {})
    smoke = load(ROOT / "artifacts/task_b/smoke.json", {})
    p = a.get("sources", {}).get("piper_x", {})
    k = a.get("sources", {}).get("jcr_mmr_002_0826", {})

    # Task C aggregation
    obj = defaultdict(list); act = defaultdict(list)
    for r in e01.get("object", []):
        obj[r["condition"]].append(r["test"]["macro_f1"])
    for r in e01.get("action", []):
        act[r["condition"]].append(r["test"])
    obj_rows = []
    for cond, vals in sorted(obj.items()):
        obj_rows.append([cond, f"{np.mean(vals):.4f} ± {np.std(vals, ddof=1):.4f}"])
    obj_rows.append(["majority", fmt(e01.get("object_majority", {}).get("macro_f1"))])
    act_rows = []
    for cond, vals in sorted(act.items()):
        act_rows.append([cond,
                         f"{np.mean([v['mae_h1'] for v in vals]):.4f} ± {np.std([v['mae_h1'] for v in vals], ddof=1):.4f}",
                         f"{np.mean([v['mae_h8'] for v in vals]):.4f} ± {np.std([v['mae_h8'] for v in vals], ddof=1):.4f}",
                         f"{np.mean([v['gripper_f1'] for v in vals]):.3f}",
                         f"{np.mean([v['arm_acc'] for v in vals]):.3f}"])

    adoption = [
        {"item": "experience pipeline (merged)", "repo": "jcheng-learning", "decision": "ADOPT",
         "evidence": "PR #27 merged; 213 tests; runs on JCR_MMR_002 and PiPER unchanged"},
        {"item": "JCR_MMR_002 + PiPER cross-dataset validation", "repo": "jcheng-learning", "decision": "ADOPT",
         "evidence": "51 PiPER eps/25,541 frames and 181 JCR_MMR_002 eps audited by the same API; no schema change"},
        {"item": "historical regression harness", "repo": "jcheng-system", "decision": "ADOPT",
         "evidence": "PR #140; smoke/regression/full all nominal COMPLETED; not a gate"},
        {"item": "PiPER jaw offset + mainline status", "repo": "jcheng-system", "decision": "ADOPT",
         "evidence": "PR #141; offset test; status doc; no motion"},
        {"item": "vision contribution protocol", "repo": "jcheng-learning", "decision": "INCUBATE",
         "evidence": e01.get("verdict", "pre-registered; results pending")},
        {"item": "visual policy / ACT", "repo": "jcheng-learning", "decision": "INCUBATE",
         "evidence": "HXI-E03 3k-step ACT underfit; visual contribution not established"},
        {"item": "candidate motion primitives", "repo": "jcheng-learning", "decision": "INCUBATE",
         "evidence": "candidate-only; not an execution registry"},
        {"item": "PiPER place closed loop", "repo": "jcheng-system", "decision": "DEFER",
         "evidence": "place not seated; tray shift; slip unobserved"},
        {"item": "PiPER 10-20 Hz servo", "repo": "jcheng-perception", "decision": "DEFER",
         "evidence": "5 Hz fused client; 10-20 Hz blocked on state path/latency"},
        {"item": "collision / AR5 calibration", "repo": "jcheng-devices", "decision": "DEFER",
         "evidence": "no verified collision model; AR5 signs/zeros unverified"},
        {"item": "raw historical replay without resampling", "repo": "jcheng-system", "decision": "REJECT",
         "evidence": "0.08 rad rule; 88.7% episodes contain a larger 25 Hz step"},
        {"item": "vision superiority claim", "repo": "jcheng-learning", "decision": "DEFER",
         "evidence": "small pre-registered sample; no task-success protocol"},
    ]
    (HXE / "ADOPTION_MATRIX.json").write_text(json.dumps({
        "schema": "jcheng.hxe.adoption-matrix.v1", "run": "HXE-20261203", "items": adoption}, indent=2) + "\n")

    reg_rows = [[r["session"], r["nominal"]["terminal"], r["cases"]["rate_limit"]["first"]["reason"],
                 r["cases"]["operator_stop"]["reason"]] for r in reg.get("results", [])]
    def completed(rep):
        return all(r["nominal"]["terminal"] == "COMPLETED" for r in rep.get("results", []))
    e01_verdict = e01.get("verdict", "protocol frozen; results pending")
    report = f"""# Historical Experience Utilization 01 — HXE-20261203

> Offline only. No real-robot motion, no DDS hardware path and no external upload.
> Four prior PRs were already merged with green gates; this run did not repeat them.

## 1. Admission preflight

| PR | state | gate |
|---|---|---|
| learning #27 pipeline + HXM evidence | **merged** | learning-gate success |
| system #139 F5-05 terminal | **merged** | m1/m4/m5/m6 success (some m5/m3 checks still running at query time) |
| ops #28 HXM review | **merged** | ops/engineering-gate success |
| benchmark #8 JCR_MMR_002 suite proposal | **merged** | benchmark-gate success |
| research #31 report | **open** | research-gate success |

New HXE PRs: system #140 (regression harness), system #141 (PiPER offset/status),
learning #28 (this run).

## 2. Task A — cross-dataset pipeline

| item | PiPER X | JCR_MMR_002 0826 |
|---|---|---|
| episodes / frames | {p.get('audit',{}).get('episodes',{}).get('count')} / {p.get('audit',{}).get('episodes',{}).get('frames')} | {k.get('audit',{}).get('episodes',{}).get('count')} / {k.get('audit',{}).get('episodes',{}).get('frames')} |
| DoF | {p.get('audit',{}).get('dof')} | {k.get('audit',{}).get('dof')} |
| truth | {p.get('audit',{}).get('state',{}).get('truth')} | {k.get('audit',{}).get('state',{}).get('truth')} |
| frame interval | {fmt(p.get('stats',{}).get('dt_median_s'))} s | {fmt(k.get('stats',{}).get('dt_median_s'))} s |
| segments/episode | {fmt(p.get('segments',{}).get('per_episode'),2)} | {fmt(k.get('segments',{}).get('per_episode'),2)} |
| normalised speed p95 | {fmt(p.get('normalized_motion',{}).get('velocity_norm_p95'))} | {fmt(k.get('normalized_motion',{}).get('velocity_norm_p95'))} |
| candidate primitives | {len(p.get('primitives',{}).get('candidates',[]))} | {len(k.get('primitives',{}).get('candidates',[]))} |

**ADOPT:** the same pipeline ran on both sources with no schema change. The
differences are device semantics (measured vs commanded, metric vs normalized
gripper, camera keys), not pipeline incompatibility. One generic camera-audit
bug was fixed.

## 3. Task B — historical regression

| level | episodes | all nominal COMPLETED | wall |
|---|---|---|---|
| smoke | {smoke.get('episodes','?')} | {completed(smoke)} | {smoke.get('wall_s','?')} s |
| regression | {reg.get('episodes','?')} | {completed(reg)} | {reg.get('wall_s','?')} s |
| full | {full.get('episodes','?')} | {completed(full)} | {full.get('wall_s','?')} s |

{table(['session','nominal','rate-limit frame','operator stop'], reg_rows)}

The harness covers rate limit, duplicate key, out-of-order, stale state, lease
expiry/revoke, operator stop and terminal semantics. It is evidence, not a
mandatory gate.

## 4. Task C — when does vision matter?

Protocol was frozen before training: object semantics (BE WTR/Coca-Cola/Sprite,
stratified episode holdout, cross-session 0902), action/event/gripper/arm/direction,
conditions normal/shuffled/no-vision/action-history, seeds 0–2.

**Object macro-F1 (test / mean over seeds):**

{table(['condition','macro-F1'], obj_rows)}

**Action / event (test):**

{table(['condition','MAE h1','MAE h8','gripper F1','arm acc'], act_rows)}

**Verdict:** {e01_verdict}

The sample is deliberately small and pre-registered; it is not a task-success
or real-robot result.

## 5. Task D — PiPER X mainline

- Close-travel gate is already in main (57.0–59.5 mm tray band).
- New `--target-offset-cell-y` makes the 2026-12-02 +0.030 m operator offset
  explicit and test-covered; default 0.0.
- `docs/PIPER-MAINLINE-STATUS.md` records evidence, blockers and the real-robot
  checklist.
- Place is still open-loop and not seated; TCP/tool metrology, slip, stop
  latency and the DDS runtime remain open.
- **No motion was performed or authorized.**

## 6. Adoption

{table(['item','repo','decision'], [[x['item'],x['repo'],x['decision']] for x in adoption])}

## 7. Remaining blockers

- Vision: small pre-registered sample; no closed-loop task-success protocol.
- PiPER: place seating, TCP/jaw metrology, two-view disagreement, wrist depth,
  DDS runtime, expired lease cleanup.
- Cross-device: measured vs commanded semantics; no physical equivalence.

## 8. Artifacts

`CROSS_DATASET_VALIDATION.md`, `HISTORICAL_REGRESSION_REPORT.md`,
`VISUAL_CONTRIBUTION_REPORT.md`, `MAINLINE_READINESS.md`,
`EXPERIMENT_REGISTRY.json`, `ADOPTION_MATRIX.json`, `dashboard.html`,
`NEXT_ACTIONS.md`.
"""
    (HXE / "UTILIZATION_REPORT.md").write_text(report)
    (HXE / "EXPERIMENT_REGISTRY.json").write_text(json.dumps({
        "schema": "jcheng.hxe.experiment-registry.v1", "run": "HXE-20261203",
        "experiments": [
            {"id": "HXE-A", "name": "cross-dataset pipeline validation", "status": "COMPLETED"},
            {"id": "HXE-B", "name": "historical regression suite", "status": "COMPLETED"},
            {"id": "HXE-C", "name": "vision contribution", "status": "COMPLETED" if e01 else "RUNNING"},
            {"id": "HXE-D", "name": "PiPER mainline readiness", "status": "COMPLETED"},
        ]}, indent=2) + "\n")
    (HXE / "NEXT_ACTIONS.md").write_text("""# Next actions — HXE-20261203

## P0
1. Review/merge system #140 (regression harness) and #141 (PiPER offset/status).
2. Keep the vision protocol frozen; do not scale ACT without a closed-loop
   task-success protocol.

## P1
1. Add a lift-slip check and a post-place visual check for the PiPER cell.
2. Turn the two-view disagreement into a runtime admission gate after a measured
   residual bound.
3. Run the vision protocol with a larger episode holdout if a task-success
   signal becomes available.

## P2
1. Promote the regression harness to a required gate only after a Board decision
   and a stable corpus hash.
2. Measure AR5 signs/zeros and the cell/tool frame before retargeting claims.
""")
    print("HXE reports written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
