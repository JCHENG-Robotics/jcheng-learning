#!/usr/bin/env python3
"""Build the HXI-20261203 self-contained dashboard (relative figures)."""

from __future__ import annotations

import json
import os
import shutil
from collections import Counter
from pathlib import Path

HXI = Path(__file__).resolve().parents[1]
RUNS = HXI.parents[1]
HXM = RUNS / "historical-experience-mining" / "HXM-20261202"
E02 = Path(os.environ.get("HXM_E02", "artifacts/e02"))
E04 = Path(os.environ.get("HXM_E04", "artifacts/e04"))


def load(p, default=None):
    try:
        return json.loads(Path(p).read_text())
    except Exception:  # noqa: BLE001
        return default


def table(headers, rows):
    th = "".join(f"<th>{h}</th>" for h in headers)
    trs = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table>"


def main() -> int:
    fig = HXI / "figures"; fig.mkdir(exist_ok=True)
    for sub in ("data", "motion", "primitives", "models", "transfer"):
        src = HXM / "figures" / sub
        if src.is_dir():
            dst = fig / sub; dst.mkdir(parents=True, exist_ok=True)
            for p in src.glob("*.png"):
                shutil.copy2(p, dst / p.name)
    for p in (E04 / "figures").glob("*.png"):
        dst = fig / "se3"; dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst / p.name)
    review = load(HXI / "evidence_review.json", {})
    rem = load(HXI / "REMEDIATION_REGISTRY.json", {})
    e02 = load(E02 / "leaderboard.json", {})
    e03 = load(HXI.parents[1].parent / "hxm-20261202" / "artifacts/e03/no_vision_controls.json", {}) if False else load(
        Path(os.environ.get("HXM_E03", "artifacts/e03")) / "no_vision_controls.json", {})
    e04 = load(E04 / "cross_embodiment_se3.json", {})
    act = load(Path(os.environ.get("HXM_ACT_FULL", "artifacts/phase4")) / "act-full-eval.json", {})
    adoption = load(HXI / "ADOPTION_MATRIX.json", {}).get("items", [])
    checks = review.get("checks", {})
    pose = e04.get("pose_ik", {})
    agg = e02.get("aggregate", [])
    best = agg[0] if agg else {}
    counts = Counter(a["decision"] for a in adoption)
    act_line = "pending" if not act else f"{act['in_distribution']['act_mae']:.4f} / {act['cross_session']['act_mae']:.4f}"
    html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"/>
<title>HXI-20261203 — Historical Experience Integration</title>
<style>
:root{{--bg:#0b1020;--card:#141b31;--ink:#e8edf7;--muted:#93a0bb;--good:#5fd18f;--bad:#ff7b7b;--warn:#ffc857;--accent:#6ea8fe}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 -apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif}}
header{{padding:34px 44px 18px;background:linear-gradient(135deg,#122048,#0b1020);border-bottom:1px solid #233052}}
h1{{margin:0 0 6px;font-size:29px}}h2{{margin:32px 0 10px;font-size:21px;color:#cfdcff}}main{{padding:0 44px 60px;max-width:1400px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:14px}}
.card{{background:var(--card);border:1px solid #233052;border-radius:12px;padding:16px}}
.kpi{{font-size:27px;font-weight:700;color:#fff}}.muted{{color:var(--muted)}}
table{{width:100%;border-collapse:collapse;background:var(--card);border:1px solid #233052;border-radius:10px;overflow:hidden;margin:10px 0 18px}}
th,td{{padding:8px 10px;border-bottom:1px solid #1e2946;text-align:left;font-size:13px;vertical-align:top}}
th{{color:#aebde0;background:#10172b}}tr:hover td{{background:#182241}}
figure{{margin:12px 0 24px;background:var(--card);border:1px solid #233052;border-radius:12px;padding:10px}}
figure img{{width:100%;height:auto;border-radius:8px;display:block}}figcaption{{color:var(--muted);font-size:12px;padding:6px 4px 0}}
.two{{display:grid;grid-template-columns:1fr 1fr;gap:18px}}@media(max-width:900px){{.two{{grid-template-columns:1fr}}main,header{{padding-left:18px;padding-right:18px}}}}
.badge{{display:inline-block;padding:2px 8px;border-radius:999px;font-size:12px;font-weight:600}}.ADOPT{{background:#123a26;color:var(--good)}}.INCUBATE{{background:#3a3212;color:var(--warn)}}.DEFER{{background:#333;color:#ccc}}.REJECT{{background:#3a1a1a;color:var(--bad)}}
code{{background:#0e1528;padding:1px 5px;border-radius:4px}}
</style></head><body><header>
<h1>Historical Experience Integration 01</h1>
<div class="muted">Run <code>HXI-20261203</code> · source <code>HXM-20261202</code> @ 6d8551a · offline · no real robot · no external upload</div>
</header><main>
<h2>At a glance</h2><div class="grid">
<div class="card"><div class="muted">evidence checks</div><div class="kpi">{sum(1 for v in checks.values() if v)}/{len(checks)}</div><div class="muted">independent review</div></div>
<div class="card"><div class="muted">confirmed runtime defect</div><div class="kpi">1</div><div class="muted">F5-05 fixed in system PR #139</div></div>
<div class="card"><div class="muted">best residual TCN (h8/h16/h32)</div><div class="kpi">{best.get('h_last_mean', 0):.4f}</div><div class="muted">CV h8 0.01774 · no neural win</div></div>
<div class="card"><div class="muted">ACT in-dist / cross</div><div class="kpi" style="font-size:20px">{act_line}</div><div class="muted">underfit; no visual claim</div></div>
<div class="card"><div class="muted">SE(3) pose success</div><div class="kpi">{pose.get('mean_success_5mm_2deg', 0)*100:.1f}%</div><div class="muted">position {pose.get('median_pos_err_m', 0)*1000:.2f} mm · orientation {pose.get('median_rot_err_deg', 0):.1f}°</div></div>
<div class="card"><div class="muted">adoption</div><div class="kpi" style="font-size:18px">A {counts.get('ADOPT',0)} · I {counts.get('INCUBATE',0)} · D {counts.get('DEFER',0)} · R {counts.get('REJECT',0)}</div><div class="muted">no automatic merge</div></div>
</div>

<h2>Evidence review</h2>
{table(["check", "result"], [[k, "PASS" if v else "FAIL"] for k, v in checks.items()])}
<p class="muted">EV-01 packaging defect fixed in 6d8551a; EV-02 CV requires the envelope clip; EV-03 ACT is sparse/underfit. See HXM_EVIDENCE_REVIEW.md.</p>

<h2>Remediation</h2>
{table(["id", "finding", "class", "status"], [[i["id"], i["finding"], i["classification"], i["status"]] for i in rem.get("items", [])])}

<h2>Experiments</h2>
<h3>E02 residual action learning</h3>
{table(["model", "chunk", "seeds", "mean final-horizon MAE", "std"], [[r["model"], r["chunk"], r["seeds"], f"{r['h_last_mean']:.5f}", f"{r['h_last_std']:.5f}"] for r in agg])}
<div class="two">
<figure><img src="figures/models/learning_curves.png" alt="HXM learning curves"/><figcaption>HXM reference learning curves</figcaption></figure>
<figure><img src="figures/models/rollout_error.png" alt="HXM rollout"/><figcaption>HXM autoregressive rollout (long-horizon instability)</figcaption></figure>
</div>
<h3>E03 visual policy controls</h3>
{table(["model", "test MAE", "cross MAE", "test h8", "cross h8"], [[n, f"{v['test']['mae']:.4f}", f"{v['cross_session']['mae']:.4f}", f"{v['test']['mae_by_horizon'][-1]:.4f}", f"{v['cross_session']['mae_by_horizon'][-1]:.4f}"] for n, v in (e03.get("results") or {}).items()])}
<h3>E04 SE(3) retarget</h3>
{table(["metric", "value"], [["median position error", f"{pose.get('median_pos_err_m',0)*1000:.2f} mm"], ["median orientation error", f"{pose.get('median_rot_err_deg',0):.1f} deg"], ["pose success <5mm/<2deg", f"{pose.get('mean_success_5mm_2deg',0)*100:.1f}%"], ["velocity violations", pose.get("velocity_violation_frames", "n/a")], ["collision", e04.get("collision",{}).get("status")]])}
<div class="two">
<figure><img src="figures/se3/se3_position_error.png" alt="SE3 position"/><figcaption>SE(3) position error</figcaption></figure>
<figure><img src="figures/se3/se3_orientation_error.png" alt="SE3 orientation"/><figcaption>SE(3) orientation error</figcaption></figure>
</div>

<h2>Adoption</h2>
{table(["item", "repo", "decision"], [[a['item'], a['repo'], f"<span class='badge {a['decision']}'>{a['decision']}</span>"] for a in adoption])}

<h2>Reports</h2>
<ul>
<li><a href="INTEGRATION_REPORT.md">INTEGRATION_REPORT.md</a></li>
<li><a href="HXM_EVIDENCE_REVIEW.md">HXM_EVIDENCE_REVIEW.md</a></li>
<li><a href="OPS_REVIEW.md">OPS_REVIEW.md</a></li>
<li><a href="EXPERIMENT_LEADERBOARD.md">EXPERIMENT_LEADERBOARD.md</a></li>
<li><a href="CROSS_EMBODIMENT_REPORT.md">CROSS_EMBODIMENT_REPORT.md</a></li>
<li><a href="ADOPTION_MATRIX.json">ADOPTION_MATRIX.json</a> · <a href="REMEDIATION_REGISTRY.json">REMEDIATION_REGISTRY.json</a></li>
<li><a href="NEXT_ACTIONS.md">NEXT_ACTIONS.md</a></li>
</ul>
<p class="muted">All figures/tables come from run artifacts. The corpus state is a command cache; no physical accuracy, dynamics or task-success claim is made.</p>
</main></body></html>"""
    (HXI / "dashboard.html").write_text(html)
    print("dashboard written", len(html))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
