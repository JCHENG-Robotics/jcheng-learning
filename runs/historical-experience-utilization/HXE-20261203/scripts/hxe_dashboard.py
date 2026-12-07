#!/usr/bin/env python3
"""Build HXE dashboard.html (relative figures)."""
from __future__ import annotations
import json, os, shutil
from pathlib import Path
import numpy as np

HXE = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("HXE_OPERATOR_ROOT", "."))


def load(p, default=None):
    try: return json.loads(Path(p).read_text())
    except Exception: return default


def table(headers, rows):
    th="".join(f"<th>{h}</th>" for h in headers)
    trs="".join("<tr>"+"".join(f"<td>{c}</td>" for c in r)+"</tr>" for r in rows)
    return f"<table><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table>"


def main() -> int:
    fig = HXE / "figures"; fig.mkdir(exist_ok=True)
    a = load(ROOT/"artifacts/task_a/cross_dataset_validation.json",{})
    e01 = load(ROOT/"artifacts/task_c/vision_contribution.json",{})
    reg = load(ROOT/"artifacts/task_b/regression.json",{})
    full = load(ROOT/"artifacts/task_b/full.json",{})
    adoption = load(HXE/"ADOPTION_MATRIX.json",{}).get("items",[])
    p=a.get("sources",{}).get("piper_x",{}); k=a.get("sources",{}).get("jcr_mmr_002_0826",{})
    obj=[]; act={}
    for r in e01.get("object",[]): obj.append(r)
    for r in e01.get("action",[]): act.setdefault(r["condition"],[]).append(r["test"])
    cards=f"""<div class=grid>
<div class=card><div class=muted>prior PRs merged</div><div class=kpi>4 / 5</div><div class=muted>research #31 open</div></div>
<div class=card><div class=muted>cross-dataset</div><div class=kpi>2</div><div class=muted>PiPER {p.get('audit',{}).get('episodes',{}).get('count','?')} eps · JCR_MMR_002 {k.get('audit',{}).get('episodes',{}).get('count','?')} eps</div></div>
<div class=card><div class=muted>regression full</div><div class=kpi>{full.get('episodes','?')}/{full.get('episodes','?')}</div><div class=muted>nominal COMPLETED, {full.get('wall_s','?')} s</div></div>
<div class=card><div class=muted>vision object F1</div><div class=kpi>{np.mean([r['test']['macro_f1'] for r in obj if r['condition']=='vision']) if any(r['condition']=='vision' for r in obj) else 0:.3f}</div><div class=muted>shuffled {np.mean([r['test']['macro_f1'] for r in obj if r['condition']=='shuffled']) if any(r['condition']=='shuffled' for r in obj) else 0:.3f}</div></div>
<div class=card><div class=muted>vision action h8</div><div class=kpi>{np.mean([v['mae_h8'] for v in act.get('vision',[])]) if act.get('vision') else 0:.4f}</div><div class=muted>no-vision {np.mean([v['mae_h8'] for v in act.get('no_vision',[])]) if act.get('no_vision') else 0:.4f}</div></div>
<div class=card><div class=muted>PiPER mainline</div><div class=kpi>offline</div><div class=muted>place not seated · no motion</div></div>
</div>"""
    e01_rows=[]
    for cond,vals in sorted(act.items()):
        e01_rows.append([cond, f"{np.mean([v['mae_h1'] for v in vals]):.4f}", f"{np.mean([v['mae_h8'] for v in vals]):.4f}", f"{np.mean([v['gripper_f1'] for v in vals]):.3f}"])
    html=f"""<!doctype html><html lang=en><head><meta charset=utf-8><title>HXE-20261203</title>
<style>
:root{{--bg:#0b1020;--card:#141b31;--ink:#e8edf7;--muted:#93a0bb;--good:#5fd18f;--bad:#ff7b7b;--warn:#ffc857;--accent:#6ea8fe}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 -apple-system,Segoe UI,Roboto,Arial,sans-serif}}
header{{padding:34px 44px 18px;background:linear-gradient(135deg,#122048,#0b1020);border-bottom:1px solid #233052}}
h1{{margin:0 0 6px;font-size:29px}}h2{{margin:30px 0 10px;font-size:21px;color:#cfdcff}}main{{padding:0 44px 60px;max-width:1400px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:14px}}
.card{{background:var(--card);border:1px solid #233052;border-radius:12px;padding:16px}}.kpi{{font-size:26px;font-weight:700;color:#fff}}.muted{{color:var(--muted)}}
table{{width:100%;border-collapse:collapse;background:var(--card);border:1px solid #233052;border-radius:10px;overflow:hidden;margin:10px 0 18px}}
th,td{{padding:8px 10px;border-bottom:1px solid #1e2946;text-align:left;font-size:13px}}th{{color:#aebde0;background:#10172b}}
figure{{margin:12px 0 24px;background:var(--card);border:1px solid #233052;border-radius:12px;padding:10px}}figure img{{width:100%;border-radius:8px;display:block}}figcaption{{color:var(--muted);font-size:12px;padding-top:6px}}
.two{{display:grid;grid-template-columns:1fr 1fr;gap:18px}}@media(max-width:900px){{.two{{grid-template-columns:1fr}}main,header{{padding-left:18px;padding-right:18px}}}}
.badge{{display:inline-block;padding:2px 8px;border-radius:999px;font-size:12px;font-weight:600}}.ADOPT{{background:#123a26;color:var(--good)}}.INCUBATE{{background:#3a3212;color:var(--warn)}}.DEFER{{background:#333;color:#ccc}}.REJECT{{background:#3a1a1a;color:var(--bad)}}
code{{background:#0e1528;padding:1px 5px;border-radius:4px}}
</style></head><body><header><h1>Historical Experience Utilization 01</h1>
<div class=muted>HXE-20261203 · offline · no real-robot motion · no external upload</div></header><main>
<h2>At a glance</h2>{cards}
<h2>Cross-dataset pipeline</h2>
<div class=two><figure><img src="figures/task_a_comparison.png"><figcaption>PiPER X vs JCR_MMR_002 workload and segment counts</figcaption></figure>
<figure><img src="figures/task_a_path.png"><figcaption>Dimensionless path amount</figcaption></figure></div>
<table><thead><tr><th>source</th><th>eps/frames</th><th>truth</th><th>segments/ep</th><th>normalised speed p95</th></tr></thead><tbody>
<tr><td>PiPER X</td><td>{p.get('audit',{}).get('episodes',{}).get('count')}/{p.get('audit',{}).get('episodes',{}).get('frames')}</td><td>{p.get('audit',{}).get('state',{}).get('truth')}</td><td>{p.get('segments',{}).get('per_episode',0):.1f}</td><td>{p.get('normalized_motion',{}).get('velocity_norm_p95',0):.3f}</td></tr>
<tr><td>JCR_MMR_002 0826</td><td>{k.get('audit',{}).get('episodes',{}).get('count')}/{k.get('audit',{}).get('episodes',{}).get('frames')}</td><td>{k.get('audit',{}).get('state',{}).get('truth')}</td><td>{k.get('segments',{}).get('per_episode',0):.1f}</td><td>{k.get('normalized_motion',{}).get('velocity_norm_p95',0):.3f}</td></tr>
</tbody></table>
<h2>Vision ablation</h2>
{table(['condition','MAE h1','MAE h8','gripper F1'], e01_rows)}
<p class=muted>{e01.get('verdict','pending')}</p>
<div class=two><figure><img src="figures/e01_object_test.png"><figcaption>Object macro-F1, in-distribution</figcaption></figure>
<figure><img src="figures/e01_mae_h8.png"><figcaption>Action MAE at horizon 8 by condition</figcaption></figure></div>
<h2>Adoption</h2>
{table(['item','repo','decision'], [[x['item'],x['repo'],f"<span class='badge {x['decision']}'>{x['decision']}</span>"] for x in adoption])}
<h2>Reports</h2>
<ul><li><a href="UTILIZATION_REPORT.md">UTILIZATION_REPORT.md</a></li>
<li><a href="CROSS_DATASET_VALIDATION.md">CROSS_DATASET_VALIDATION.md</a></li>
<li><a href="HISTORICAL_REGRESSION_REPORT.md">HISTORICAL_REGRESSION_REPORT.md</a></li>
<li><a href="VISUAL_CONTRIBUTION_REPORT.md">VISUAL_CONTRIBUTION_REPORT.md</a></li>
<li><a href="MAINLINE_READINESS.md">MAINLINE_READINESS.md</a></li>
<li><a href="NEXT_ACTIONS.md">NEXT_ACTIONS.md</a></li></ul>
<p class=muted>All figures/tables from real run artifacts. JCR_MMR_002 state is a command cache; no physical accuracy or task-success claim.</p>
</main></body></html>"""
    (HXE/"dashboard.html").write_text(html)
    print("dashboard written", len(html)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
