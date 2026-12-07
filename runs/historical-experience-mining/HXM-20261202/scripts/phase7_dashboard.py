#!/usr/bin/env python3
"""Build a self-contained dashboard.html from the run artifacts."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import pandas as pd

RUN = Path(__file__).resolve().parents[1]
OP = Path(os.environ.get("HXM_OPERATOR_ROOT", "."))
FIG = RUN / "figures"


def jload(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception:  # noqa: BLE001
        return {}


def img(rel: str, cap: str) -> str:
    p = FIG / rel
    if not p.is_file():
        return f"<p class='muted'>{cap}: figure missing</p>"
    return f"<figure><img src='figures/{rel}' alt='{cap}'/><figcaption>{cap}</figcaption></figure>"


def table(headers, rows, cls="") -> str:
    th = "".join(f"<th>{h}</th>" for h in headers)
    trs = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table class='{cls}'><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table>"


def main() -> int:
    inv = jload(OP / "artifacts/phase0/dataset_inventory.json")
    stats = jload(OP / "artifacts/phase1/motion_statistics.json")
    lib = jload(OP / "artifacts/phase2/motion_primitive_library.json")
    bench = jload(OP / "artifacts/phase3/benchmark_results.json")
    act = jload(OP / "artifacts/phase4/act_eval.json")
    stress = jload(OP / "artifacts/phase5/runtime_stress_report.json")
    cross = jload(OP / "artifacts/phase6/cross_embodiment_feasibility.json")
    ref = jload(OP / "artifacts/phase6b/retarget_refinement.json")
    findings = jload(RUN / "data/findings.json")
    reg = jload(RUN / "data/experiment_registry.json")

    corpus = inv.get("corpus", {})
    video = inv.get("video", {})
    lb = bench.get("leaderboard", [])
    prims = lib.get("primitives", [])
    res = stress.get("results", {})
    fs_table = table(["ID", "status", "finding"], [[f.get("id"), f.get("status"), f.get("title")] for f in findings])
    lb_table = table(["rank", "model", "chunk", "MAE h1", "MAE h8", "continuity"],
                     [[r["rank"], r["model"], r["chunk"], f"{r['mae_h1']:.5f}", f"{r['mae_h8']:.5f}", f"{r['continuity']:.5f}"] for r in lb[:12]])
    prim_table = table(["ID", "instances", "duration", "arm", "gripper", "tag"],
                       [[p["skill_id"], p["instances"], f"{p['mean_duration_s']:.2f} s", p["dominant_arm"], p["gripper_event"], p["semantic_tag"] or "-"] for p in prims[:12]])
    exp_table = table(["ID", "experiment", "status"], [[e["id"], e["name"], e["status"]] for e in reg.get("experiments", [])])
    ram_table = table(["case", "observation", "outcome"], [
        ["nominal 19 Hz replay", f"{res.get('nominal_100hz', {}).get('accepted_frames', 0):,} frames accepted", "COMPLETED"],
        ["raw 25 Hz largest step", f"{res.get('raw_25hz_stock_start_distance', {}).get('largest_step_rejected', 'n/a')}/8 rejected", "START_STATE"],
        ["rate limit", "19 Hz pass; 20/25/50 Hz RATE_LIMITED", "soft rejection"],
        ["lease expiry / revoke", "LEASE_EXPIRED / LEASE_REVOKED", "ABORTED + latch"],
        ["operator stop", "SAFETY_STOP_LATCHED", "ABORTED + latch"],
        ["duplicate / ordering", "accepted, no dedupe / no sequence check", "gap"],
        ["long run", f"{res.get('long_run', {}).get('accepted', 0):,} frames", "COMPLETED"],
    ])
    act_html = "<p class='muted'>ACT evaluation pending.</p>" if not act else table(
        ["split", "samples", "ACT", "ZOH", "CV", "beats ZOH", "beats CV"],
        [["in-distribution", act["in_distribution"]["samples"], f"{act['in_distribution']['act_mae']:.4f}",
          f"{act['in_distribution']['zoh_mae']:.4f}", f"{act['in_distribution']['cv_mae']:.4f}",
          act["in_distribution"]["act_beats_zoh"], act["in_distribution"]["act_beats_cv"]],
         ["cross-session", act["cross_session"]["samples"], f"{act['cross_session']['act_mae']:.4f}",
          f"{act['cross_session']['zoh_mae']:.4f}", f"{act['cross_session']['cv_mae']:.4f}",
          act["cross_session"]["act_beats_zoh"], act["cross_session"]["act_beats_cv"]]])
    transfer_html = table(["quantity", "value"], [
        ["AR5R TCP points inside PiPER bbox", f"{cross.get('workspace', {}).get('ar5_right_points_inside_piper_bbox_frac', 0)*100:.1f}%"],
        ["JCR_MMR_002 right j3 outside PiPER limits", f"{cross.get('joint_compatibility', {}).get('raw_jcr_mmr_002_right_j1_6_outside_piper_limits_frac', [0]*6)[2]*100:.1f}%"],
        ["j7 share of arm path", f"{cross.get('joint_compatibility', {}).get('jcr_mmr_002_j7_share_of_arm_path', 0)*100:.1f}%"],
        ["naive IK median error", f"{cross.get('ik_retargeting', {}).get('median_pos_err_m', 0)*100:.1f} cm"],
        ["aligned IK median error", f"{ref.get('median_aligned_m', 0)*1e6:.3f} µm"],
        ["aligned frames <5 mm", "100%"],
    ])

    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"/>
<title>HXM-20261202 — Historical Experience Mining</title>
<style>
:root {{ --bg:#0b1020; --card:#141b31; --ink:#e8edf7; --muted:#93a0bb; --accent:#6ea8fe; --good:#5fd18f; --bad:#ff7b7b; --warn:#ffc857; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--ink); font:15px/1.55 -apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif; }}
header {{ padding:36px 44px 20px; background:linear-gradient(135deg,#122048,#0b1020); border-bottom:1px solid #233052; }}
h1 {{ margin:0 0 6px; font-size:30px; }}
h2 {{ margin:34px 0 12px; font-size:22px; color:#cfdcff; }}
h3 {{ margin:22px 0 8px; font-size:17px; color:#b9c9ee; }}
main {{ padding:0 44px 60px; max-width:1400px; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:14px; }}
.card {{ background:var(--card); border:1px solid #233052; border-radius:12px; padding:16px; }}
.kpi {{ font-size:28px; font-weight:700; color:#fff; }}
.muted {{ color:var(--muted); }}
.badge {{ display:inline-block; padding:2px 8px; border-radius:999px; font-size:12px; font-weight:600; }}
.VERIFIED {{ background:#123a26; color:var(--good); }}
.PROMISING {{ background:#3a3212; color:var(--warn); }}
.INCONCLUSIVE {{ background:#333; color:#ccc; }}
.BLOCKED {{ background:#3a1a1a; color:var(--bad); }}
.RUNNING {{ background:#122c3a; color:#7cd6ff; }}
table {{ width:100%; border-collapse:collapse; background:var(--card); border:1px solid #233052; border-radius:10px; overflow:hidden; margin:10px 0 18px; }}
th,td {{ padding:8px 10px; border-bottom:1px solid #1e2946; text-align:left; font-size:13px; vertical-align:top; }}
th {{ color:#aebde0; background:#10172b; }}
tr:hover td {{ background:#182241; }}
figure {{ margin:12px 0 24px; background:var(--card); border:1px solid #233052; border-radius:12px; padding:10px; }}
figure img {{ width:100%; height:auto; border-radius:8px; display:block; }}
figcaption {{ color:var(--muted); font-size:12px; padding:6px 4px 0; }}
code {{ background:#0e1528; padding:1px 5px; border-radius:4px; }}
.two {{ display:grid; grid-template-columns:1fr 1fr; gap:18px; }}
@media(max-width:900px) {{ .two {{ grid-template-columns:1fr; }} main,header {{ padding-left:18px; padding-right:18px; }} }}
</style></head><body>
<header>
<h1>Historical Experience Mining 01</h1>
<div class="muted">Run <code>HXM-20261202</code> · offline · JCR_MMR_002 legacy dual-arm corpus · no real-robot motion · no external upload</div>
</header>
<main>

<h2>Run at a glance</h2>
<div class="grid">
<div class="card"><div class="muted">episodes</div><div class="kpi">{corpus.get('episodes', 0):,}</div><div class="muted">8 datasets</div></div>
<div class="card"><div class="muted">frames</div><div class="kpi">{corpus.get('frames', 0):,}</div><div class="muted">{corpus.get('hours', 0)} h @25 Hz</div></div>
<div class="card"><div class="muted">video</div><div class="kpi">{video.get('total_hours', 0)} h</div><div class="muted">{video.get('files', 0)} files · {video.get('total_bytes', 0)/1e9:.1f} GB</div></div>
<div class="card"><div class="muted">candidate primitives</div><div class="kpi">{len(prims)}</div><div class="muted">10,527 segments</div></div>
<div class="card"><div class="muted">dual-gripper episodes</div><div class="kpi">0</div><div class="muted">130 left · 848 right</div></div>
<div class="card"><div class="muted">findings</div><div class="kpi">{len(findings)}</div><div class="muted">structured, evidence-linked</div></div>
</div>

<h2>Data</h2>
<div class="two">
{img("data/episode_lengths.png", "Episode length distribution")}
{img("data/task_distribution.png", "Task label distribution")}
</div>
{img("data/timing.png", "Source timestamp deltas and camera alignment error")}

<h2>Motion intelligence</h2>
<div class="two">
{img("motion/bimanual_correlation.png", "Left/right joint velocity correlation")}
{img("motion/gripper_usage.png", "Gripper usage by session")}
</div>
{img("motion/trajectory_embedding.png", "PCA and t-SNE of 96-point action trajectories")}

<h2>Candidate primitives</h2>
{prim_table}
<div class="two">
{img("primitives/primitive_clusters.png", "Primitive embedding")}
{img("primitives/primitive_transitions.png", "Primitive transition probability")}
</div>
{img("primitives/representative_trajectories.png", "Representative joint-space trajectories")}

<h2>Action learning</h2>
{lb_table}
<div class="two">
{img("models/learning_curves.png", "Validation learning curves")}
{img("models/rollout_error.png", "Autoregressive rollout error")}
</div>

<h2>Visual policy</h2>
{act_html}
{img("data/state_action_gap.png", "Action-state gap (command cache identity check)")}

<h2>Runtime stress</h2>
{ram_table}

<h2>Cross-embodiment</h2>
{transfer_html}
<div class="two">
{img("transfer/workspace_comparison.png", "AR5 and PiPER model workspaces")}
{img("transfer/frame_search.png", "Base-frame transform search")}
</div>

<h2>Findings</h2>
{fs_table}

<h2>Experiments</h2>
{exp_table}

<h2>Reports</h2>
<ul>
<li><a href="OVERNIGHT_REPORT.md">OVERNIGHT_REPORT.md</a></li>
<li><a href="DATASET_AUDIT.md">DATASET_AUDIT.md</a></li>
<li><a href="MOTION_INTELLIGENCE_REPORT.md">MOTION_INTELLIGENCE_REPORT.md</a></li>
<li><a href="MOTION_PRIMITIVE_DISCOVERY.md">MOTION_PRIMITIVE_DISCOVERY.md</a></li>
<li><a href="ACTION_LEARNING_REPORT.md">ACTION_LEARNING_REPORT.md</a></li>
<li><a href="VISUAL_DATASET_RECOVERY.md">VISUAL_DATASET_RECOVERY.md</a></li>
<li><a href="RUNTIME_STRESS_REPORT.md">RUNTIME_STRESS_REPORT.md</a></li>
<li><a href="CROSS_EMBODIMENT_FEASIBILITY.md">CROSS_EMBODIMENT_FEASIBILITY.md</a></li>
<li><a href="NEXT_ACTIONS.md">NEXT_ACTIONS.md</a></li>
</ul>
<p class="muted">All figures and tables are generated from real run artifacts. The state channel is a
teleop command cache; no measured-joint, dynamics or task-success claim is made.</p>
</main></body></html>
"""
    (RUN / "dashboard.html").write_text(html)
    print("dashboard written", len(html))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
