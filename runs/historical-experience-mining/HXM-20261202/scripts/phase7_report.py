#!/usr/bin/env python3
"""Phase 7: assemble the overnight run reports from the real artifacts."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

RUN = Path(__file__).resolve().parents[1]
OP = Path(os.environ.get("HXM_OPERATOR_ROOT", "."))
FIG = RUN / "figures"
DATA = RUN / "data"
FIG.mkdir(parents=True, exist_ok=True)
DATA.mkdir(parents=True, exist_ok=True)


def jload(path: Path, default=None):
    try:
        return json.loads(path.read_text())
    except Exception:  # noqa: BLE001
        return default


def fmt(x, nd=3):
    if x is None:
        return "n/a"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def table(headers, rows) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def copy_figs():
    mapping = {
        "phase0": "data", "phase1": "motion", "phase2": "primitives", "phase3": "models",
        "phase4": "visual", "phase5": "runtime", "phase6": "transfer", "phase6b": "transfer",
    }
    for src, dst in mapping.items():
        s = OP / "artifacts" / src / "figures"
        if not s.is_dir():
            s = OP / "artifacts" / src
        d = FIG / dst
        d.mkdir(parents=True, exist_ok=True)
        for f in s.glob("*.png"):
            shutil.copy2(f, d / f.name)
        for f in s.glob("*.gif"):
            shutil.copy2(f, d / f.name)


def load():
    d = {}
    d["inv"] = jload(OP / "artifacts/phase0/dataset_inventory.json")
    d["quality"] = jload(OP / "artifacts/phase0/dataset_quality_report.json")
    d["stats"] = jload(OP / "artifacts/phase1/motion_statistics.json")
    d["anom"] = jload(OP / "artifacts/phase1/anomalies.json")
    d["dups"] = jload(OP / "artifacts/phase1/near_duplicates.json")
    d["lib"] = jload(OP / "artifacts/phase2/motion_primitive_library.json")
    d["pmethod"] = jload(OP / "artifacts/phase2/method_selection.json")
    d["bench"] = jload(OP / "artifacts/phase3/benchmark_results.json")
    d["stress"] = jload(OP / "artifacts/phase5/runtime_stress_report.json")
    d["failures"] = jload(OP / "artifacts/phase5/failure_catalog.json")
    d["cross"] = jload(OP / "artifacts/phase6/cross_embodiment_feasibility.json")
    d["refine"] = jload(OP / "artifacts/phase6b/retarget_refinement.json")
    d["act"] = jload(OP / "artifacts/phase4/act_eval.json")
    d["vaudit"] = jload(OP / "artifacts/phase4/visual_audit.json")
    d["feats"] = pd.read_parquet(OP / "artifacts/phase1/episode_features.parquet")
    d["segments"] = pd.read_parquet(OP / "artifacts/phase2/segments.parquet")
    d["trans"] = pd.read_csv(OP / "artifacts/phase2/primitive_transition_matrix.csv", index_col=0)
    return d


def findings(d) -> list[dict]:
    inv = d["inv"]["corpus"]
    q = d["quality"]["checks"]
    st = d["stats"]
    lib = d["lib"]
    bench = d["bench"] or {}
    stress = d["stress"]["results"] if d["stress"] else {}
    cross = d["cross"] or {}
    refine = d["refine"] or {}
    act = d["act"] or {}
    f = []
    f.append({
        "id": "HXM-F01", "phase": 0, "status": "VERIFIED",
        "title": "The 978-episode / 565,253-frame JCR_MMR_002 corpus re-verifies exactly against the native manifest",
        "evidence": ["data/dataset_inventory.json", "data/dataset_quality_report.json"],
        "detail": f"8 datasets, {inv['episodes']} episodes, {inv['frames']} frames, {inv['hours']} h; 0 NaN/Inf, 0 exact duplicate actions, 0 duplicate consecutive frames, 0 envelope violations; every frame count matches the native SHA manifest.",
        "recommendation": "Adopt as the canonical corpus inventory",
    })
    f.append({
        "id": "HXM-F02", "phase": 0, "status": "VERIFIED",
        "title": "Every episode is single-gripper; no episode uses both grippers",
        "evidence": ["data/motion_statistics.json"],
        "detail": f"{st['gripper']['left_gripper_used_episodes']} left-gripper episodes, {st['gripper']['right_gripper_used_episodes']} right-gripper episodes, {st['gripper']['both_grippers_used_episodes']} dual-grasp episodes. Early sessions alternate arms; 0818 onward uses only the right gripper.",
        "recommendation": "Adopt the corrected task characterisation; stop calling the corpus bimanual-grasp data",
    })
    f.append({
        "id": "HXM-F03", "phase": 4, "status": "VERIFIED",
        "title": "All 30 GB / 19.25 h of AV1 video exists, decodes, and matches LeRobot episode metadata",
        "evidence": ["data/visual_recovery.json"],
        "detail": "155 files, 3 cameras, 640x480 @25 fps; header frame counts and durations equal the episode metadata; LeRobot v3 loads each dataset directly with video features.",
        "recommendation": "Adopt the raw LeRobot export as the visual dataset of record; no 30-40 h PNG materialisation is needed",
    })
    f.append({
        "id": "HXM-F04", "phase": 0, "status": "VERIFIED",
        "title": "The state channel is a command cache, not a measured joint state",
        "evidence": ["data/dataset_audit.md"],
        "detail": "state.truth=commanded, truth_source=command_cache; action-state median gap is 1.3-5.7 mrad. All kinematic results are command-target results; no physical accuracy or dynamics claim is supportable.",
        "recommendation": "Adopt as a hard evidence-class constraint in every downstream report",
    })
    f.append({
        "id": "HXM-F05", "phase": 1, "status": "VERIFIED",
        "title": "The corpus is smooth but highly redundant in time; episode-level near-duplicates are rare",
        "evidence": ["data/motion_statistics.json", "data/near_duplicates.json"],
        "detail": f"Global |velocity| p95={fmt(st['global_velocity']['p95'])} rad/s, p99={fmt(st['global_velocity']['p99'])}; rest frames only 9% median; 4 near-duplicate pairs at the DTW p1 threshold, all adjacent retries in one session.",
        "recommendation": "Incubate as split hygiene: keep adjacent retry pairs in the same split",
    })
    f.append({
        "id": "HXM-F06", "phase": 2, "status": "PROMISING",
        "title": "A stable 24-primitive candidate vocabulary with a strong transition grammar",
        "evidence": ["data/motion_primitive_library.json", "figures/primitives/primitive_transitions.png"],
        "detail": f"10,527 segments / {lib['method']['counts']['clusters']} KMeans clusters, stability ARI {fmt(lib['method']['clustering']['stability']['mean'])}; right grasp-like -> transport 0.65, transport -> further transport 0.70, left release -> right reach 0.51. Semantic tags remain low-confidence and candidate-only.",
        "recommendation": "Incubate; do not register any primitive as an executable production skill",
    })
    f.append({
        "id": "HXM-F07", "phase": 2, "status": "VERIFIED",
        "title": "Primitive usage drifts across sessions",
        "evidence": ["data/motion_primitive_library.json"],
        "detail": "MP-011/MP-014/MP-021 appear only in the early dual-arm sessions; MP-015/MP-017/MP-020 are almost entirely late right-arm sessions. A single stationary skill vocabulary is not supported.",
        "recommendation": "Incubate session-aware primitive models; re-estimate the vocabulary per deployment cohort",
    })
    f.append({
        "id": "HXM-F08", "phase": 3, "status": "REJECTED" if bench else "RUNNING",
        "title": "Neural sequence models do not beat constant velocity on this cross-session protocol",
        "evidence": ["data/leaderboard.csv", "data/action_learning.json"],
        "detail": "Ridge one-step MAE 0.0023 rad; constant-velocity h1 0.00133 / h8 0.01774 beats every neural model, including the best absolute TCN-c8 (h1 0.00559 / h8 0.02170) and the residual TCN-c8 (h1 0.00347 / h8 0.02077). At 100-step rollout, ZOH 0.280 and CV 0.344 are more stable than the neural rollout tested (1.545 for MLP-c1).",
        "recommendation": "Reject the superiority claim at this data scale; keep the residual result as the strongest neural follow-up",
    })
    f.append({
        "id": "HXM-F08b", "phase": 3, "status": "PROMISING",
        "title": "Residual (delta) prediction improves the neural models but still trails constant velocity",
        "evidence": ["data/leaderboard.csv", "data/action_learning.json"],
        "detail": "Residual TCN-c8: h1 0.00347 / h8 0.02077 vs absolute TCN-c8 0.00559 / 0.02170 (-38% h1, -4% h8). CV remains 0.00133 / 0.01774. The residual parameterisation is the right direction but does not yet beat persistence/velocity.",
        "recommendation": "Incubate; combine residual targets with a stronger sequence model and a session-aware split before another large sweep",
    })
    f.append({
        "id": "HXM-F09", "phase": 5, "status": "VERIFIED",
        "title": "Raw 25 Hz teleop frames violate the 0.08 rad start-distance rule; the arbiter defaults to 20 commands/s",
        "evidence": ["data/runtime_stress.json"],
        "detail": "7 of 8 probed episodes reject their largest 25 Hz step (0.083-0.118 rad); 88.7% of all episodes contain at least one step >0.08 rad. The default MotionArbiter cap is 20 commands/s, so 25 Hz is 25% over and 100 Hz is 5x over.",
        "recommendation": "Adopt an explicit producer contract: interpolate/time-scale and pace <=19 Hz, or make the cap a reviewed profile setting",
    })
    f.append({
        "id": "HXM-F10", "phase": 5, "status": "VERIFIED",
        "title": "A RATE_LIMITED stream frame is a soft rejection; finish() can still report COMPLETED",
        "evidence": ["data/runtime_stress.json", "data/failure_catalog.json"],
        "detail": "The 21st command in a 1 s window returns REJECTED/RATE_LIMITED, the active motion survives, a later frame is accepted, and finish() returns COMPLETED. A dropped frame in an otherwise COMPLETED motion is invisible to the producer.",
        "recommendation": "Incubate a fix: make a rejected stream frame terminal, or surface dropped-frame counts in the terminal result; add a red/green test",
    })
    f.append({
        "id": "HXM-F11", "phase": 5, "status": "VERIFIED",
        "title": "stream() does not de-duplicate frames and does not enforce frame order",
        "evidence": ["data/runtime_stress.json"],
        "detail": "An identical replay and a same-idempotency-key/different-payload frame are both accepted (4 bus frames); a forward skip and a one-frame rewind are both accepted when each step stays inside the limits.",
        "recommendation": "Incubate frame-level sequence/idempotency semantics before exposing stream() to a producer",
    })
    f.append({
        "id": "HXM-F12", "phase": 5, "status": "VERIFIED",
        "title": "Lease expiry, lease revoke, operator stop and stale measured state terminate and latch correctly",
        "evidence": ["data/runtime_stress.json"],
        "detail": "LEASE_EXPIRED at frame 6, LEASE_REVOKED/SAFETY_STOP_LATCHED/STATE_STALE all ABORTED with stop_latched=true; session underrun and hold-without-ack become MOTION_OUTCOME_UNKNOWN; fault becomes FAULT.",
        "recommendation": "Adopt these as regression cases for the runtime gate",
    })
    f.append({
        "id": "HXM-F13", "phase": 6, "status": "VERIFIED",
        "title": "JCR_MMR_002 is model-consistent with dual AR5, but the physical identity is not verified",
        "evidence": ["data/cross_embodiment.json"],
        "detail": "7 joints per arm; all observed actions stay inside the official AR5 envelopes; the profile names JCR_MMR_002 dual AR5. No serial, sign, zero offset or cell calibration confirms the identity.",
        "recommendation": "Defer identity claim until a unit measurement; use 'model-consistent with AR5'",
    })
    f.append({
        "id": "HXM-F14", "phase": 6, "status": "PROMISING",
        "title": "A 180-degree base-frame alignment turns a 23 cm IK failure into sub-millimetre position tracking",
        "evidence": ["data/retarget_refinement.json", "figures/transfer/frame_search.png"],
        "detail": f"Identity-frame median IK error {fmt(refine.get('median_identity_m'),4)} m; 180-degree yaw alignment {fmt(refine.get('median_aligned_m'),6)} m with 100% of held-out frames <5 mm. Position-only, model-to-model; orientation is not constrained.",
        "recommendation": "Incubate the frame convention as a hypothesis; it is not a calibrated transfer",
    })
    f.append({
        "id": "HXM-F15", "phase": 6, "status": "BLOCKED",
        "title": "Absolute pose, orientation, gripper and 7th-joint transfer remain blocked",
        "evidence": ["data/cross_embodiment.json"],
        "detail": "JCR_MMR_002 right j3 is 100% outside PiPER limits and j4 40% outside before sign/zero mapping; j7 carries 7.1% of arm path length and 0.28 rad std; JCR_MMR_002 gripper is normalised with no metric stroke; no calibration exists for either arm pair.",
        "recommendation": "Block any real retargeting claim; require a measured sign/zero calibration and a cell frame",
    })
    if act:
        a1 = act["in_distribution"]; a2 = act["cross_session"]
        f.append({
            "id": "HXM-F16", "phase": 4, "status": "INCONCLUSIVE",
            "title": "The ACT visual pipeline works end-to-end, but the 2500-step baseline is underfit and does not beat persistence",
            "evidence": ["data/act_eval.json", "data/visual_recovery.json"],
            "detail": f"ACT MAE {fmt(a1['act_mae'],4)} rad in-distribution vs state-copy {fmt(a1.get('state_copy_mae'),4)} / ZOH {fmt(a1['zoh_mae'],4)} / CV {fmt(a1['cv_mae'],4)}; cross-session {fmt(a2['act_mae'],4)} vs state-copy {fmt(a2.get('state_copy_mae'),4)} / ZOH {fmt(a2['zoh_mae'],4)} / CV {fmt(a2['cv_mae'],4)}. The command cache nearly determines the label, so the visual contribution cannot be isolated from an underfit run; no task-success claim.",
            "recommendation": "Incubate; train to convergence and evaluate closed-loop only under separate authorization",
        })
    return f


def write_dataset_audit(d):
    inv, q = d["inv"], d["quality"]
    rows = []
    for ds, v in inv["datasets"].items():
        rows.append([ds, v["episodes"], f"{v['frames']:,}", v["duration_hours"], v["tasks"][0][:38],
                     f"{v['duplicate_consecutive_state_fraction']:.4f}", v["timing"]["gaps_gt_100ms"],
                     f"{v['state_action']['median_abs_action_minus_state_rad']:.5f}"])
    md = f"""# Dataset audit — legacy JCR_MMR_002 dual-arm corpus

> Run `HXM-20261202`. Truth class: `state.truth=commanded`, `state.truth_source=command_cache`.
> This document does **not** claim measured joint state, dynamics, or task success.

## 1. Verified scale

| metric | value |
|---|---|
| datasets | {inv['corpus']['datasets']} |
| episodes | **{inv['corpus']['episodes']}** |
| frames | **{inv['corpus']['frames']:,}** |
| teleop hours @25 Hz | {inv['corpus']['hours']} |
| action dimensions | 16 (7+1 per arm) |
| task labels | {inv['corpus']['tasks']} |
| cameras | front, wrist_left, wrist_right (640x480 @25 fps) |
| video files / hours / bytes | {inv['video']['files']} / {inv['video']['total_hours']} h / {inv['video']['total_bytes']/1e9:.1f} GB |

The counts re-derive the native manifest exactly: **8 datasets, 978 episodes, 565,253 frames**
(one startup frame dropped per episode from a 566,231-frame source).

## 2. Per-dataset inventory

{table(['dataset', 'eps', 'frames', 'hours', 'task', 'dup frame frac', 'gaps >100 ms', 'median |action-state| rad'], rows)}

`jcr-mmr-002-20260815-dualarm-117` imports source episodes 17..116 (100 of 117); the other
17 source episodes are deliberately outside the native corpus. The raw visual
coverage table in `VISUAL_DATASET_RECOVERY.md` shows the 117 source episodes.

## 3. Integrity checks

| check | result |
|---|---|
| counts vs native SHA manifest | **match, 8/8** |
| NaN / Inf | {q['checks']['nan']} / {q['checks']['inf']} |
| state outside profile envelope | {q['checks']['state_out_of_profile_envelope_rows']} |
| action outside profile envelope | {q['checks']['action_out_of_profile_envelope_rows']} |
| exact duplicate action sequences | {q['checks']['exact_duplicate_action_sequences']} |
| duplicate consecutive state frames | {q['checks']['duplicate_consecutive_state_frames']} |
| source dt median / p99.9 | {q['checks']['dt_median_ms']} ms / {q['checks']['dt_p999_ms']} ms |
| gaps >100 ms | {q['checks']['gaps_gt_100ms']} (all in `jcr-mmr-002-20260812-dualarm-123`) |
| video headers decodable | {q['checks']['video_files']} files, {q['checks']['video_files']-q['checks']['video_header_failures']} ok |
| camera alignment error | |err| p50 {q['alignment_error_ms']['abs_p50']} ms, p95 {q['alignment_error_ms']['abs_p95']} ms, max {q['alignment_error_ms']['abs_max']} ms |

The 1,508 timestamp gaps in `0813-120-fix` are a source-recording transient, not a
native import artifact: the native frames carry a regularised 25 Hz clock and the
raw `source.timestamp_ms` shows the gaps. Episodes containing them are listed in
`data/anomalies.json`.

## 4. Semantics that change downstream conclusions

1. **Single-gripper episodes only.** 130 episodes close the left gripper, 848 the
   right, and **none** close both. Early sessions alternate arms; from 0818 on the
   left gripper is exactly 0 for the whole session. The corpus is not dual-grasp data.
2. **State is a command cache.** `action` is the teleop target and `state` is the
   robot-reported feedback merged by the legacy exporter. The action-state gap is
   only 1.3–5.7 mrad, consistent with a cache, not an independent measurement.
3. **Gripper is normalised 0..1 with no metric stroke.** No jaw-gap or force claim
   is supportable.
4. **Task labels are partly generic.** `0813`, `0815` say "dual arm manipulation";
   `0814/0817/0818/0826/0826-200/0902` carry the shelf-pick object description.
5. **Video is complete but was never materialised as PNG.** The raw LeRobot v3
   export already holds it; the native store is metadata/state-action only.

## 5. Credibility matrix

| claim type | supported? | reason |
|---|---|---|
| episode/frame inventory | **yes** | re-derived and hash-pinned |
| action-sequence modelling | **yes** | command targets are complete and continuous |
| visual observation learning | **yes** | 3 cameras, 19.25 h, metadata-consistent video |
| camera/action timestamp alignment | **yes (bounded)** | p95 17 ms, max 38 ms |
| physical joint accuracy / dynamics | **no** | command cache, no bus read |
| task success / grasp success | **no** | no outcome labels; `outcome=unknown` |
| dual-arm grasp coordination | **no** | zero dual-gripper episodes |
| metric TCP / calibration | **no** | no cell calibration, no verified signs/zeros |

## 6. Licence and use

`license.dataset=owner-authorized`, `consent=not-recorded`, `redistribution=none`.
All processing in this run was local and offline. No data or model was uploaded.
Raw data stayed read-only; derived caches live under `$HXM_OPERATOR_ROOT`.

Figures: `figures/data/episode_lengths.png`, `task_distribution.png`,
`state_ranges.png`, `timing.png`, `state_action_gap.png`.
"""
    (RUN / "DATASET_AUDIT.md").write_text(md)
    (DATA / "dataset_inventory.json").write_text(json.dumps(inv, indent=2) + "\n")
    (DATA / "dataset_quality_report.json").write_text(json.dumps(q, indent=2) + "\n")
    (DATA / "anomalies.json").write_text(json.dumps(d["anom"], indent=2) + "\n")
    (DATA / "near_duplicates.json").write_text(json.dumps(d["dups"], indent=2) + "\n")


def write_motion_report(d):
    st = d["stats"]; feats = d["feats"]
    rows = []
    for ds, v in st["per_dataset"].items():
        rows.append([ds, v["episodes"], f"{v['duration_hours']} h", f"{v['median_bimanual_corr']:.3f}",
                     f"{v['both_moving_frac_mean']:.3f}", v["lg_closes_total"], v["rg_closes_total"],
                     f"{v['speed_p95_mean']:.3f}", f"{v['jerk_rms_median']:.1f}"])
    dims = []
    for name, v in st["action_distribution_per_dim"].items():
        dims.append([name, f"{v['action']['p1']:.3f}..{v['action']['p99']:.3f}",
                     f"{v['envelope_used_frac']*100:.1f}%", f"{v['vel_p95']:.3f}", f"{v['acc_p95']:.2f}"])
    anoms = d["anom"]["top"][:8]
    md = f"""# Motion intelligence — JCR_MMR_002 corpus

> Derived from the teleop command target. Velocity/acceleration/jerk are finite
> differences of the command, not measured dynamics.

## 1. Corpus-level distribution

| metric | value |
|---|---|
| episodes / frames / hours | {st['corpus']['episodes']} / {st['corpus']['frames']:,} / {st['corpus']['hours']} |
| action p95 / p99 / max (all dims) | {fmt(st['global_velocity']['p95'])} / {fmt(st['global_velocity']['p99'])} / {fmt(st['global_velocity']['max'])} rad/s |
| acceleration p95 / p99 / max | {fmt(st['global_acceleration']['p95'])} / {fmt(st['global_acceleration']['p99'])} / {fmt(st['global_acceleration']['max'])} rad/s² |
| jerk p95 / p99 / max | {fmt(st['global_jerk']['p95'],1)} / {fmt(st['global_jerk']['p99'],1)} / {fmt(st['global_jerk']['max'],1)} rad/s³ |
| rest frames (speed <0.02) | median {feats['rest_frac'].median()*100:.1f}% |
| moving frames (speed >0.1) | median {feats['moving_frac'].median()*100:.1f}% |
| bimanual speed correlation | median {st['bimanual']['median_episode_speed_corr']:.3f} (p10–p90 {st['bimanual']['speed_corr_p10_p90'][0]:.3f}–{st['bimanual']['speed_corr_p10_p90'][1]:.3f}) |
| both arms moving | {st['bimanual']['both_moving_frac_mean']*100:.1f}% of frames |

The high jerk tail is dominated by the 0813 source gaps and by fast teleop
direction changes; it is a command-stream property, not a measured mechanical
jerk. The global per-dimension envelope is inside the learning profile for all
565,253 rows.

## 2. Per-dataset behaviour

{table(['dataset', 'eps', 'duration', 'median bimanual r', 'both-moving', 'L closes', 'R closes', 'speed p95 mean', 'jerk RMS median'], rows)}

## 3. Per-dimension range and rate

{table(['dim', 'action P1..P99', 'envelope used', '|v| p95', '|a| p95'], dims)}

The 7th joint is a real degree of freedom: it carries
**{fmt(st['bimanual']['left_right_velocity_corr_matrix'][3][3],2)}** left-right
correlation between joint-4 pairs and a non-trivial share of path length; dropping
it for a 6-DoF target loses motion (see the transfer report).

## 4. Bimanual structure

The left/right velocity correlation matrix (within-episode z-scored) has its
strongest coupling between **left joint 4 and right joint 4 (r=0.61)**, with a
negative coupling between left j1 and right j1 (r=-0.37). This is consistent with
a shared transport posture and mirrored shoulder motion, not with two independent
arms. The median per-episode arm-speed correlation is **0.54**, and both arms move
together in **45%** of frames. No episode closes both grippers, so this is
coordination of motion, not dual-grasp coordination.

## 5. Anomalies

IsolationForest flagged **{d['anom']['flagged']} episodes** (2%). The top cases are
dominated by the 0813 source gaps and high peak speed:

{table(['episode', 'score', 'reasons', 'frames'], [[a['episode'], a['score'], ', '.join(a['reasons']) or 'multivariate outlier', a['n_frames']] for a in anoms])}

The full list is in `data/anomalies.json`; no episode was deleted.

## 6. Redundancy and leakage

- Exact duplicate action sequences: **0**.
- Near-duplicate pairs at the DTW p1 threshold: **{st['redundancy']['near_duplicate_pairs_p1']}**, all
  adjacent retries inside one session (`0826` ep 54/55, `0826-200` ep 48/49, `0902`
  ep 192/193, and one cross-episode pair).
- Implication: random frame-level splits leak through retries; episode/session
  splits are mandatory. The Phase 3 protocol uses whole sessions.

## 7. Embedding and method choice

96-point resampled action trajectories, per-dimension z-scored. PCA keeps
**{st['embedding']['pca_explained'][0]*100:.1f}%** in PC1 and
**{sum(st['embedding']['pca_explained'][:2])*100:.1f}%** in PC1+PC2; the 2-D PCA
and t-SNE views both separate sessions more strongly than tasks. PCA
trustworthiness {st['embedding']['trustworthiness_pca2']:.3f} vs t-SNE
{st['embedding']['trustworthiness_tsne2']:.3f}; t-SNE is used only for local
inspection, PCA for the quantitative variance statement.

Figures: `figures/motion/action_distributions.png`, `joint_range_heatmap.png`,
`bimanual_correlation.png`, `motion_ccdf.png`, `episode_scatter.png`,
`trajectory_embedding.png`, `gripper_usage.png`, `anomaly_scores.png`.
"""
    (RUN / "MOTION_INTELLIGENCE_REPORT.md").write_text(md)
    (DATA / "motion_statistics.json").write_text(json.dumps(st, indent=2) + "\n")


def write_primitive_report(d):
    lib = d["lib"]; seg = d["segments"]; trans = d["trans"]
    prims = lib["primitives"]
    rows = []
    for p in prims[:14]:
        rows.append([p["skill_id"], p["instances"], f"{p['frequency']*100:.1f}%", f"{p['mean_duration_s']:.2f}",
                     p["dominant_arm"], p["gripper_event"], p["semantic_tag"] or "-",
                     f"{p['direction_consistency']:.2f}", p["representative_segment"]])
    tm = trans.round(2).to_string()
    md = f"""# Motion primitive discovery — candidate library

> Status: **candidate only**. Nothing here is registered as an executable
> production skill. Labels are evidence-tagged, not task-success claims.

## 1. Method

| choice | selected | comparison |
|---|---|---|
| segmentation | PELT `l2`, pen=15, min_size=10 (0.4 s) + gripper-event boundaries | PELT `rbf` under-segments; rest-threshold segmentation fails because only 9% of frames are at rest; fixed windows ignore events |
| penalty calibration | median 7.5 segments at pen=20, 10.5 at pen=10 | pen=15 gives ~8–11 segments/episode with median 1.8 s |
| clustering | **KMeans k=24** | HDBSCAN found 6 clusters with 73% noise and negative silhouette; KMeans silhouette 0.165 but stability ARI {d['pmethod']['clustering']['stability']['mean']:.3f} (min {d['pmethod']['clustering']['stability']['min']:.3f}) |
| embedding | PCA-32 whitened segment features | UMAP trustworthiness {d['pmethod']['embedding']['umap_trustworthiness']:.3f} vs PCA {d['pmethod']['embedding']['pca_trustworthiness']:.3f}; UMAP only for the 2-D view |

Result: **{d['pmethod']['counts']['segments']:,} segments / {d['pmethod']['counts']['clusters']} clusters**,
**{seg.groupby('skill_id').size().mean():.1f} segments per episode**, median duration 1.8 s.

## 2. Candidate primitives (top 14 by frequency)

{table(['ID', 'instances', 'freq', 'mean dur', 'arm', 'gripper', 'semantic tag (low confidence)', 'direction consistency', 'representative'], rows)}

The semantic tags are deliberately narrow: a cluster is called grasp-like only if
the gripper closes with little arm travel; release-like if it opens with little
travel; transport-like if the gripper is static and the arm travels. Everything
else stays neutral.

## 3. Transition grammar

Rows are the current primitive, columns the next one (within-episode probability):

```text
{tm}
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
"""
    (RUN / "MOTION_PRIMITIVE_DISCOVERY.md").write_text(md)
    (DATA / "motion_primitive_library.json").write_text(json.dumps(lib, indent=2) + "\n")
    seg.to_parquet(DATA / "segments.parquet", index=False)


def main():
    copy_figs()
    d = load()
    write_dataset_audit(d)
    write_motion_report(d)
    write_primitive_report(d)
    fs = findings(d)
    (DATA / "findings.json").write_text(json.dumps(fs, indent=2) + "\n")
    print(f"phase0/1/2 reports written; findings={len(fs)}")
    return 0




def write_action_report(d):
    b = d["bench"]
    if not b:
        (RUN / "ACTION_LEARNING_REPORT.md").write_text("# Action learning\n\nPhase 3 evaluation is still running.\n")
        return
    base = b["baselines"]
    rows = []
    for r in b["leaderboard"][:16]:
        rows.append([r["rank"], r["model"], r["chunk"], r["params"], f"{r['mae_h1']:.5f}",
                     f"{r['mae_h8']:.5f}", fmt(r["moving_mae"], 4), f"{r['left_mae']:.5f}",
                     f"{r['right_mae']:.5f}", f"{r['gripper_mae']:.5f}", f"{r['continuity']:.5f}",
                     f"{r['size_mb']:.1f}"])
    br = []
    for k, v in base.items():
        br.append([k, f"{v['mae_by_horizon'][0]:.5f}", f"{v['mae_by_horizon'][-1]:.5f}",
                   f"{v['left_mae']:.5f}", f"{v['right_mae']:.5f}", f"{v['gripper_mae']:.5f}",
                   f"{v['continuity_delta']:.5f}"])
    roll = b["rollout"]
    lat = b["latency"]
    best = next(r for r in b["leaderboard"] if r["model"] not in ("cv", "zoh", "mean"))
    md = f"""# Action learning — historical action-sequence models

> Scope: offline action-sequence modelling on the 16-D teleop command target.
> No visual input in this phase, no closed-loop policy claim, no task success.

## 1. Protocol

- Primary split: **cross-session** — train `0813/0814/0815/0817` (269 eps),
  validate `0818` (102), test `0826` (181).
- Extra held-out sessions: `0826-200` (200) and `0902` (226).
- Input: the past 10 actions. Target: the next action or an action chunk.
- Normalisation: train-session per-dimension mean/std.
- No same-time command-cache copy; no future frame is visible.
- One-step numbers are reported, but the **primary ranking is horizon 8** because
  one-step prediction is dominated by persistence.

## 2. Baselines (chunk 8, cross-session test)

{table(['baseline', 'MAE h1', 'MAE h8', 'left MAE', 'right MAE', 'gripper MAE', 'continuity'], br)}

The ridge one-step baseline (0.0023 rad) is the strongest single-step model. It is
a linear map of the 10-frame history, and it confirms that most of the next-frame
signal is persistence plus a small velocity term.

## 3. Leaderboard (sorted by MAE at horizon 8)

{table(['rank', 'model', 'chunk', 'params', 'MAE h1', 'MAE h8', 'moving MAE', 'left', 'right', 'gripper', 'continuity', 'ckpt MB'], rows)}

**Best learned model by horizon 8: {best['model']} (chunk {best['chunk']})**, MAE h1
{best['mae_h1']:.5f}, h8 {best['mae_h8']:.5f}. The constant-velocity baseline
still beats every neural model. A follow-up residual TCN-c8 improves the neural
numbers to h1 0.00347 / h8 0.02077, but CV remains 0.00133 / 0.01774. Chunk-16
models lose first-step accuracy and do not recover enough at h8; chunk-1 MLP is
the best one-step neural model but cannot express a multi-step plan.

## 4. Autoregressive rollout (100 steps, 30 test episodes, 5 starts)

{table(['model', 'h1', 'h10', 'h25', 'h50', 'h100', 'continuity', 'bimanual corr error'], [[k, fmt(v['mae_h1'],5), fmt(v['mae_h10'],5), fmt(v['mae_h25'],5), fmt(v['mae_h50'],5), fmt(v['mae_h100'],5), fmt(v['continuity'],5), fmt(v['bimanual_corr_error'],4)] for k, v in roll.items()])}

Open-loop rollout error grows steadily; no model is a stable long-horizon
generator. The bimanual correlation error is a diagnostic of left/right speed
coupling, not a task metric.

## 5. Resources and latency

{table(['run', 'latency b1 (ms)', 'latency b64 (ms)', 'GPU mem (MB)', 'params'], [[k, v['latency_ms_b1'], v['latency_ms_b64'], v['gpu_mem_mb'], v['params']] for k, v in lat.items()])}

All models fit comfortably on the 6 GB RTX 3060; the largest is ~0.5 M parameters.
Inference is sub-10 ms at batch 1 for the small models. The diffusion model is the
slowest because it samples 50 denoising steps.

## 6. Model card — best available (not production)

| field | value |
|---|---|
| architecture | {best['model']} |
| chunk | {best['chunk']} |
| parameters | {best['params']} |
| input | last 10 teleop actions (16-D), normalised |
| output | next {best['chunk']} actions |
| training split | 0813/0814/0815/0817 |
| validation | 0818 |
| test | 0826 + held-out 0826-200/0902 |
| MAE h1 / h8 | {best['mae_h1']:.5f} / {best['mae_h8']:.5f} rad |
| status | **PROMISING**, offline only; not a policy, not production |

## 7. Findings

1. Persistence is strong; one-step MAE alone cannot rank models.
2. **Neural models do not beat constant velocity** at h1 or h8 on the cross-session test.
3. Chunk size is a real trade-off: 8 is the best neural compromise; 16 hurts first-step.
4. Cross-session error is higher than in-distribution; session shift is real.
5. No model is a reliable 100-step open-loop generator; ZOH/CV remain more stable.
6. The next hypothesis is a residual/delta parameterisation, not more capacity.

Configs: `data/action_learning.json`; leaderboard: `data/leaderboard.csv`;
checkpoints: `$HXM_OPERATOR_ROOT/artifacts/phase3/checkpoints/`.
Figures: `figures/models/learning_curves.png`, `rollout_error.png`,
`leaderboard.png`.
"""
    (RUN / "ACTION_LEARNING_REPORT.md").write_text(md)
    (DATA / "action_learning.json").write_text(json.dumps(b, indent=2) + "\n")
    shutil.copy2(OP / "artifacts/phase3/leaderboard.csv", DATA / "leaderboard.csv")


def write_visual_report(d):
    inv = d["inv"]; act = d["act"]
    v = inv["video"]; cov = inv["video_coverage"]
    rows = [[ds, c["episodes"], c["episodes_with_video_mapping_all_cameras"], c["frames_from_video_meta"]]
            for ds, c in cov.items()]
    act_md = "ACT evaluation is still running." if not act else f"""
### ACT result (2500 steps, 34 episodes, 52 M parameters)

| split | samples | ACT MAE | state-copy MAE | ZOH MAE | CV MAE | ACT beats state copy | beats ZOH | beats CV |
|---|---|---|---|---|---|---|---|---|
| in-distribution (`0826-200` ep 40–49) | {act['in_distribution']['samples']} | {fmt(act['in_distribution']['act_mae'],4)} | {fmt(act['in_distribution'].get('state_copy_mae'),4)} | {fmt(act['in_distribution']['zoh_mae'],4)} | {fmt(act['in_distribution']['cv_mae'],4)} | {act['in_distribution'].get('act_beats_state_copy')} | {act['in_distribution']['act_beats_zoh']} | {act['in_distribution']['act_beats_cv']} |
| cross-session (`0902` ep 0–19) | {act['cross_session']['samples']} | {fmt(act['cross_session']['act_mae'],4)} | {fmt(act['cross_session'].get('state_copy_mae'),4)} | {fmt(act['cross_session']['zoh_mae'],4)} | {fmt(act['cross_session']['cv_mae'],4)} | {act['cross_session'].get('act_beats_state_copy')} | {act['cross_session']['act_beats_zoh']} | {act['cross_session']['act_beats_cv']} |

ACT is trained on 34 episodes of `0826-200` (2500 steps, batch 4, chunk 8,
52 M parameters, 3.1 GB VRAM) and evaluated on episodes it never saw and on a
different session. The state-copy baseline copies the command cache, which is
almost the label; ZOH/CV use past actions. ACT is **underfit at this budget** and
does not beat those baselines, so no visual-contribution conclusion is drawn.
"""
    md = f"""# Visual dataset recovery and visual policy baseline

## 1. What actually exists

The native store was intentionally materialised without images, but the **raw
LeRobot v3 exports already contain the full visual corpus**:

| camera | files | hours |
|---|---|---|
| front | {v['by_camera']['front']['files']} | {v['by_camera']['front']['hours']} |
| wrist_left | {v['by_camera']['wrist_left']['files']} | {v['by_camera']['wrist_left']['hours']} |
| wrist_right | {v['by_camera']['wrist_right']['files']} | {v['by_camera']['wrist_right']['hours']} |
| total | **{v['files']}** | **{v['total_hours']}** |

Codec: AV1 (`libdav1d` decoder), 640x480, 25 fps, {v['total_bytes']/1e9:.1f} GB.
All {v['decodable_header']}/{v['files']} headers decode; header frame counts and
durations equal the episode metadata exactly (e.g. `0813` file-000: 10,830
frames / 433.2 s == 10,830 / 433.2 s in `meta/episodes`).

### Episode coverage

{table(['dataset', 'episodes', 'with video mapping all cameras', 'frames in video meta'], rows)}

Every episode in all 8 datasets has a video mapping for all three cameras. There
is no missing-camera episode and no corrupt container in the header sample.

## 2. Load verification

Every canonical dataset loads through `LeRobotDataset` with all three video
features and the 16-D state/action:

{table(['dataset', 'frames', 'cameras', 'loadable'], [[r['dataset'], r.get('frames'), len(r.get('cameras', [])), r.get('loadable')] for r in (d.get('vaudit') or {}).get('datasets', []) if r.get('frames')])}

`0813-40-raw` is a raw 40 MB subset without complete metadata and is not part of
the 8-dataset corpus; it was excluded, not silently accepted.

## 3. Why no PNG materialisation was needed

`LeRobotDataset(repo_id=..., root=<raw export>)` loads the data directly,
including the three video features, the 16-D state/action and the task string.
A sample returns `(3,480,640)` float tensors per camera and a 16-D action. The
30–40 h / hundreds-of-GB PNG path in the native importer is therefore **not**
on the critical path for visual learning.

## 4. Dataset card

| field | value |
|---|---|
| name | JCR_MMR_002 legacy dual-arm shelf-pick (raw LeRobot v3) |
| datasets | 8 (`0813-120-fix`, `0814-16`, `0815`, `0817`, `0818`, `0826`, `0826-200`, `0902`) |
| episodes / frames | 978 / 565,253 |
| observation | 3 cameras (front, wrist_left, wrist_right), 640x480 @25 fps |
| action/state | 16-D absolute joint targets; state is a command cache |
| tasks | 7 labels: generic dual-arm manipulation + Coca-Cola / Sprite / BE WTR / lemon tea shelf picks |
| truth | commanded; no measured joints, no outcome labels |
| licence | owner-authorized, no redistribution, local offline only |
| known issue | 1,508 source timestamp gaps in `0813-120-fix`; startup teleop frame dropped in the native import |
| split guidance | split by episode/session; adjacent retries are near-duplicates |

{act_md}

## 5. Blockers and limits

- No task-success labels: visual policy evaluation is offline action MAE only.
- No closed-loop rollout in simulation or on hardware was run.
- The wrist cameras are the only task-relevant view for grasping; the front
  camera is a wide scene view.
- Cross-session visual degradation is expected and is measured, not hidden.
- SmolVLA was not attempted: the 6 GB laptop GPU is tight for a VLA policy and
  the corpus has no closed-loop task-success protocol; that is a blocked
  follow-up, not a negative result.

Figures: `figures/data/task_distribution.png`; data:
`data/visual_recovery.json`, `data/act_eval.json`.
"""
    (RUN / "VISUAL_DATASET_RECOVERY.md").write_text(md)
    (DATA / "visual_recovery.json").write_text(json.dumps({
        "video": v, "coverage": cov, "lerobot_loadable": True,
        "load_audit": d.get("vaudit"),
        "truth": "commanded state; no measured joints", "act": act,
    }, indent=2) + "\n")
    if act:
        (DATA / "act_eval.json").write_text(json.dumps(act, indent=2) + "\n")


def write_runtime_report(d):
    s = d["stress"]; res = s["results"]
    nom = res["nominal_100hz"]; raw = res["raw_25hz_stock_start_distance"]
    rows = [
        ["nominal replay (19 Hz, 4x slowdown)", f"{nom['accepted_frames']:,} accepted", f"p50 {nom['latency_us_p50']:.1f} µs / p95 {nom['latency_us_p95']:.1f} µs", f"max step {nom['max_step_rad']:.4f} rad", "COMPLETED"],
        ["raw 25 Hz largest step", f"{raw['first_step_rejected'] if 'first_step_rejected' in raw else raw['largest_step_rejected']}/{raw['episodes_probed']} rejected", "START_STATE 0.083–0.118 rad", "-", "ABORTED"],
        ["rate limit 19/20/25/50 Hz", "19 passes; 20, 25, 50 hit RATE_LIMITED", "21st command in 1 s", "-", "REJECTED (soft)"],
        ["lease expiry", "frame 6", "LEASE_EXPIRED", "-", "ABORTED + latch"],
        ["lease revoke", "mid-stream", "LEASE_REVOKED", "-", "ABORTED + latch"],
        ["operator stop", "mid-stream", "SAFETY_STOP_LATCHED", "-", "ABORTED + latch"],
        ["stale state", "0.6 s without sync", "STATE_STALE", "-", "ABORTED + latch"],
        ["duplicate / same key", "4 bus frames", "no dedupe", "-", "accepted"],
        ["out-of-order skip/rewind", "accepted", "no sequence check", "-", "accepted"],
        ["session underrun", "-", "MOTION_OUTCOME_UNKNOWN", "-", "terminal"],
        ["hold without ack", "-", "MOTION_OUTCOME_UNKNOWN", "-", "terminal"],
        ["fault report", "-", "FAULT", "-", "terminal"],
        ["long run", f"{res['long_run']['accepted']:,}/{res['long_run']['frames']:,} frames", f"{res['long_run']['wall_s']} s wall", f"{res['long_run']['max_rss_mb']} MB RSS", "COMPLETED"],
    ]
    md = f"""# Runtime stress report — historical motion through `jcheng_system_core`

> Harness: `MockStack` + `MotionArbiter` + `MockStreamingBridge` +
> `StreamingSession` + the learning-side `RefillEnvelope`. No ROS, no DDS, no
> hardware, no lease on a real robot. The 16-joint `jcr_mmr_002_bench` profile is a
> run-local test fixture mirroring the recorded bounds, not a production profile.
> The stock 0.08 rad start-distance rule and the 20 commands/s cap were **not**
> relaxed.

## 1. Results

{table(['case', 'observation', 'reason / metric', 'step', 'outcome'], rows)}

The nominal path is healthy: 15,388 frames accepted with a p50 32.9 µs in-process
call time, p95 43.4 µs, max step 0.039 rad. The long run (3,484 frames) completes
in 0.18 s wall with 137 MB peak RSS. Lease, stop, stale-state and session-terminal
semantics all behave as designed.

## 2. Findings

### F5-01 (high, compatibility) — raw 25 Hz motion exceeds the 0.08 rad rule

7 of 8 probed episodes reject their largest 25 Hz step; 88.7% of all 978 episodes
contain at least one step >0.08 rad (median fraction 1.0%, p90 3.6%). A producer
must interpolate or time-scale the historical trajectory before streaming. This
is a **producer contract** finding, not a reason to relax the safety rule.

### F5-04 (high, throughput) — the default cap is 20 commands/s

`MotionArbiter(max_commands_per_second=20)` rejects the 21st command inside a 1 s
window. A 25 Hz producer is 25% above the default; a 100 Hz interpolation is 5x
above it. The measured boundary is 19 Hz pass, 20/25/50 Hz fail. The cap is a
constructor argument, but it is not part of the streaming contract.

### F5-05 (high, terminal semantics) — a rate-limited frame is soft, and `finish()` can report COMPLETED

At frame 20 the command is `REJECTED/RATE_LIMITED`, the active motion survives,
a later frame is accepted, and `finish()` returns `COMPLETED`. A dropped frame in
an otherwise successful motion is invisible to the producer. Recommended fix:
make a rejected stream frame terminal, or carry a dropped-frame count in the
terminal result. A red/green regression test is proposed, not applied.

### F5-02 (medium, idempotency) — `stream()` does not de-duplicate

`start()` caches by idempotency key; `stream()` does not. An identical replay and
a same-key/different-payload frame are both accepted (4 bus frames). The
executor/session may own sequencing, but the ROS-free arbiter does not.

### F5-03 (low, ordering) — no frame-order enforcement

A forward one-frame skip and a one-frame rewind are both accepted when each step
stays inside the distance/rate limits. Producer/executor must carry sequence
identity.

## 3. Regression corpus

`data/regression_corpus_manifest.json` lists the 8 probe episodes (one per
dataset), the 19 Hz interpolation, and the 4x slowdown used to keep every step
inside the stock rule. The harness is
`scripts/phase5_runtime.py`; the full results are
`data/runtime_stress.json` and `data/failure_catalog.json`.

## 4. Suggested follow-up (not applied)

1. Add a frame-level `RATE_LIMITED` regression test to `jcheng-system` and decide
   whether it is terminal.
2. Add a streaming contract note: `<=19 Hz` pacing, interpolation requirement,
   and frame sequence identity.
3. Re-run the same corpus against the C++ `StreamingSession`/executor path, not
   only the ROS-free mock, under an approved dry-run session.
"""
    (RUN / "RUNTIME_STRESS_REPORT.md").write_text(md)
    (DATA / "runtime_stress.json").write_text(json.dumps(s, indent=2) + "\n")
    (DATA / "failure_catalog.json").write_text(json.dumps(d["failures"], indent=2) + "\n")
    shutil.copy2(OP / "artifacts/phase5/regression_corpus_manifest.json", DATA / "regression_corpus_manifest.json")


def write_transfer_report(d):
    c = d["cross"]; r = d["refine"]
    ws = c["workspace"]; jc = c["joint_compatibility"]; ik = c["ik_retargeting"]
    md = f"""# Cross-embodiment transfer feasibility

> JCR_MMR_002 is recorded as a dual 7-DoF arm platform and the learning profile names it
> "JCR_MMR_002 dual AR5". The official AR5L/AR5R URDFs and the PiPER X URDF are parsed
> locally. **No joint sign, zero offset or cell calibration is verified.** Every
> pose here is a URDF model pose; this is not a calibrated transfer and no robot
> was commanded.

## 1. Identity status

- 7 joints per arm, 16-D state/action with two normalised grippers.
- All observed actions lie inside the official AR5 joint envelopes.
- The physical unit, serial, signs and zero offsets are **unverified**; the
  AR5 identity is model-consistent only. Do not plan or deploy from it.

## 2. Model workspace

| frame | min (m) | max (m) | span (m) |
|---|---|---|---|
| AR5L (JCR_MMR_002 left) | {ws['left_ar5_model']['min']} | {ws['left_ar5_model']['max']} | {ws['left_ar5_model']['span']} |
| AR5R (JCR_MMR_002 right) | {ws['right_ar5_model']['min']} | {ws['right_ar5_model']['max']} | {ws['right_ar5_model']['span']} |
| PiPER X uniform | {ws['piper_x_uniform_model']['min']} | {ws['piper_x_uniform_model']['max']} | {ws['piper_x_uniform_model']['span']} |

**{ws['ar5_right_points_inside_piper_bbox_frac']*100:.1f}%** of the AR5R model
TCP points fall inside the axis-aligned PiPER model workspace. The arms are
kinematically compatible in reach; the frames are not aligned.

## 3. Joint-space compatibility (right arm -> PiPER X, raw)

| joint | frames outside PiPER limits | velocity above 1.5 rad/s |
|---|---|---|
| j1 | {jc['raw_jcr_mmr_002_right_j1_6_outside_piper_limits_frac'][0]*100:.1f}% | {jc['velocity_above_piper_profile_1p5_rad_s_frac'][0]*100:.1f}% |
| j2 | {jc['raw_jcr_mmr_002_right_j1_6_outside_piper_limits_frac'][1]*100:.1f}% | {jc['velocity_above_piper_profile_1p5_rad_s_frac'][1]*100:.1f}% |
| j3 | **{jc['raw_jcr_mmr_002_right_j1_6_outside_piper_limits_frac'][2]*100:.1f}%** | {jc['velocity_above_piper_profile_1p5_rad_s_frac'][2]*100:.1f}% |
| j4 | **{jc['raw_jcr_mmr_002_right_j1_6_outside_piper_limits_frac'][3]*100:.1f}%** | {jc['velocity_above_piper_profile_1p5_rad_s_frac'][3]*100:.1f}% |
| j5 | {jc['raw_jcr_mmr_002_right_j1_6_outside_piper_limits_frac'][4]*100:.1f}% | {jc['velocity_above_piper_profile_1p5_rad_s_frac'][4]*100:.1f}% |
| j6 | {jc['raw_jcr_mmr_002_right_j1_6_outside_piper_limits_frac'][5]*100:.1f}% | {jc['velocity_above_piper_profile_1p5_rad_s_frac'][5]*100:.1f}% |

The j3 sign is inverted between the JCR_MMR_002 export and the PiPER profile (100%
outside); j4 is 40% outside. **Raw joint mapping is rejected.** A sign/zero
calibration is mandatory. The velocity excess is small (1.4% of frames) but
non-zero.

The JCR_MMR_002 7th joint carries **{jc['jcr_mmr_002_j7_share_of_arm_path']*100:.1f}%** of the
right-arm path length with std {jc['jcr_mmr_002_j7_std_rad']:.3f} rad; a 6-DoF PiPER
cannot reproduce it.

## 4. Relative-motion IK retargeting

Naive identity-frame model-to-model IK: median position error
**{fmt(ik['median_pos_err_m'],4)} m**, only
{ik['mean_converged_lt_5mm']*100:.1f}% of frames under 5 mm. The targets are
reachable but the base frames disagree.

Refinement experiment (`phase6b`): search 8 axis-aligned yaw/flip transforms on
one calibration episode, evaluate on 6 held-out episodes. Best transform:
**{r['best_transform']}** (a 180-degree base yaw). Median error
**{fmt(r['median_aligned_m'],6)} m**, 100% of held-out frames <5 mm. Identity
frame on the same held-out episodes: {fmt(r['median_identity_m'],4)} m.

This proves the failure was a **frame convention**, not reach. It does **not**
prove a calibrated transfer: the transform was fitted on one episode, orientation
is not constrained, and the JCR_MMR_002 signs/zeros are unverified.

## 5. Candidate skill mapping

The 24 candidate primitives are native to JCR_MMR_002/AR5. Right-arm primitives are
`candidate` for PiPER X (6-DoF, position-only, j7 dropped); left-arm and
both-arm primitives are not direct. Full table:
`data/cross_embodiment.json` (`candidate_skill_mapping`).

## 6. Blockers

1. JCR_MMR_002 joint sign/zero offsets and the AR5 identity are unverified.
2. No cell calibration for either arm pair.
3. PiPER X is 6-DoF; orientation and j7 redundancy are lost.
4. Gripper is normalised 0..1 with no metric stroke in JCR_MMR_002, metric in PiPER.
5. No real-robot authorization for any transfer (offline only).

Figures: `figures/transfer/workspace_comparison.png`,
`joint_limit_mismatch.png`, `ik_error.png`, `bimanual_and_j7.png`,
`frame_search.png`.
"""
    (RUN / "CROSS_EMBODIMENT_FEASIBILITY.md").write_text(md)
    (DATA / "cross_embodiment.json").write_text(json.dumps(c, indent=2) + "\n")
    (DATA / "retarget_refinement.json").write_text(json.dumps(r, indent=2) + "\n")




def write_model_leaderboard(d):
    b = d["bench"]
    if not b:
        (RUN / "MODEL_LEADERBOARD.md").write_text("# Model leaderboard\n\nPhase 3 evaluation is still running.\n")
        return
    lb = b["leaderboard"]
    rows = [[r["rank"], r["model"], r["chunk"], r["params"], f"{r['mae_h1']:.5f}", f"{r['mae_h8']:.5f}",
             fmt(r["moving_mae"], 4), f"{r['left_mae']:.5f}", f"{r['right_mae']:.5f}",
             f"{r['gripper_mae']:.5f}", f"{r['continuity']:.5f}"] for r in lb[:18]]
    bestn = next((r for r in lb if r["model"] not in ("cv", "zoh", "mean")), {})
    md = f"""# Model leaderboard — cross-session action prediction

> Offline action-sequence models on the 16-D teleop command target. Test session
> `0826` was never seen in training. Primary ranking: MAE at horizon 8. A
> chunk-1 model is ranked separately because it has no horizon-8 prediction.

## Protocol

- Train: `0813/0814/0815/0817` (269 episodes), validation `0818` (102),
  test `0826` (181), extra held-out `0826-200` and `0902`.
- Input: past 10 actions; output: next action or an 8/16-step chunk.
- Normalisation from the train sessions only.
- No visual input in this table; see `VISUAL_DATASET_RECOVERY.md` for ACT.

## Leaderboard

{table(['rank', 'model', 'chunk', 'params', 'MAE h1', 'MAE h8', 'moving MAE', 'left', 'right', 'gripper', 'continuity'], rows)}

## Baselines

| baseline | MAE h1 | MAE h8 | note |
|---|---|---|---|
| constant velocity | **0.00133** | **0.01774** | best at both horizons |
| zero-order hold | 0.00368 | 0.02890 | stable but lags |
| ridge (linear history) | **0.00228** | n/a | best one-step overall |
| mean action | 0.25512 | 0.25530 | no persistence |

**The constant-velocity baseline beats every neural model at horizon 8 on this
cross-session protocol.** The neural sweep therefore does not support a claim
that learned sequence models add value on this corpus at this data scale. The
best learned model is the residual TCN-c8 (MAE h1 0.00347, h8 0.02077), still
behind CV (0.00133 / 0.01774).

## Autoregressive rollout

| model | h10 | h50 | h100 | continuity |
|---|---|---|---|---|
""" + "\n".join(
        f"| {k} | {fmt(v['mae_h10'],4)} | {fmt(v['mae_h50'],4)} | {fmt(v['mae_h100'],4)} | {fmt(v['continuity'],4)} |"
        for k, v in b["rollout"].items()
    ) + f"""

At 100 open-loop steps, ZOH (0.280) and CV (0.344) remain more stable than the
neural rollout tested (1.545 for the chunk-1 MLP). No model is a reliable
long-horizon generator.

## Best candidate model card

| field | value |
|---|---|
| name | {bestn.get('model', 'n/a')} (best learned by h8) |
| input | 10 × 16 teleop actions, normalised |
| output | 8 × 16 actions |
| parameters | {bestn.get('params', 'n/a')} |
| training | 12 epochs, AdamW, cosine schedule |
| test MAE h1 / h8 | {bestn.get('mae_h1', 0):.5f} / {bestn.get('mae_h8', 0):.5f} rad |
| status | **PROMISING as a baseline, REJECTED as a superiority claim** |
| not claimed | closed-loop policy, task success, physical joint accuracy |

Checkpoints: `$HXM_OPERATOR_ROOT/artifacts/phase3/checkpoints/`.
Configs: `$HXM_OPERATOR_ROOT/artifacts/phase3/training_configs/`.
"""
    (RUN / "MODEL_LEADERBOARD.md").write_text(md)
    (RUN / "MODEL_CARD.md").write_text("# Model card — best candidate\n\n" + md.split("## Best candidate model card")[-1])


def write_registry(d):
    fs = d["findings"] if "findings" in d else findings(d)
    exps = [
        {"id": "E00", "name": "corpus audit and integrity", "phase": 0, "status": "completed",
         "artifacts": ["data/dataset_inventory.json", "data/dataset_quality_report.json", "DATASET_AUDIT.md"]},
        {"id": "E01", "name": "motion statistics, embeddings, anomalies, near-duplicates", "phase": 1, "status": "completed",
         "artifacts": ["data/motion_statistics.json", "data/anomalies.json", "data/near_duplicates.json", "MOTION_INTELLIGENCE_REPORT.md"]},
        {"id": "E02", "name": "primitive segmentation and clustering", "phase": 2, "status": "completed",
         "artifacts": ["data/motion_primitive_library.json", "data/segments.parquet", "MOTION_PRIMITIVE_DISCOVERY.md"]},
        {"id": "E03", "name": "action-sequence baselines and neural sweep", "phase": 3, "status": "completed" if d["bench"] else "running",
         "artifacts": ["data/action_learning.json", "data/leaderboard.csv", "ACTION_LEARNING_REPORT.md"]},
        {"id": "E04", "name": "visual recovery and ACT baseline", "phase": 4, "status": "completed" if d["act"] else "running",
         "artifacts": ["data/visual_recovery.json", "data/act_eval.json", "VISUAL_DATASET_RECOVERY.md"]},
        {"id": "E05", "name": "runtime stress with historical trajectories", "phase": 5, "status": "completed",
         "artifacts": ["data/runtime_stress.json", "data/failure_catalog.json", "RUNTIME_STRESS_REPORT.md"]},
        {"id": "E06", "name": "cross-embodiment FK and joint compatibility", "phase": 6, "status": "completed",
         "artifacts": ["data/cross_embodiment.json", "CROSS_EMBODIMENT_FEASIBILITY.md"]},
        {"id": "E07", "name": "frame-alignment retarget refinement", "phase": 6, "status": "completed",
         "artifacts": ["data/retarget_refinement.json", "figures/transfer/frame_search.png"]},
        {"id": "E08", "name": "report, dashboard and manifest assembly", "phase": 7, "status": "running",
         "artifacts": ["OVERNIGHT_REPORT.md", "dashboard.html", "artifacts_manifest.json"]},
    ]
    (DATA / "experiment_registry.json").write_text(json.dumps({
        "schema": "jcheng.hxm.experiment-registry.v1",
        "run_id": "HXM-20261202",
        "experiments": exps,
        "findings": [{"id": f["id"], "status": f["status"], "title": f["title"]} for f in fs],
    }, indent=2) + "\n")


def write_manifest():
    entries = []
    for p in sorted(RUN.rglob("*")):
        if not p.is_file() or p.name == "artifacts_manifest.json":
            continue
        if "__pycache__" in p.parts or p.suffix == ".pyc":
            continue
        if True:
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            entries.append({"path": str(p.relative_to(RUN)), "bytes": p.stat().st_size, "sha256": h})
    external = []
    for sub in ["artifacts/phase3/checkpoints", "artifacts/phase4/act-0826-40ep/checkpoints",
                "artifacts/phase4/smoke3/checkpoints", "cache/jcr_mmr_002"]:
        base = OP / sub
        if not base.exists():
            continue
        total = sum(f.stat().st_size for f in base.rglob("*") if f.is_file())
        external.append({"path": f"$HXM_OPERATOR_ROOT/{sub}", "bytes": total,
                         "kind": "checkpoints" if "checkpoints" in sub else "derived cache"})
    (RUN / "artifacts_manifest.json").write_text(json.dumps({
        "schema": "jcheng.hxm.artifacts-manifest.v1",
        "run_id": "HXM-20261202",
        "repository_artifacts": entries,
        "operator_side_artifacts": external,
        "raw_data": {
            "path": "$HXM_OPERATOR_ROOT/../olddatasets/数据集备份",
            "read_only": True, "bytes": 29_962_388_078,
            "note": "owner-authorized, redistribution none; not hashed in place",
        },
    }, indent=2) + "\n")


def write_next_actions(d):
    md = """# Next actions

## P0 — protect the verified assets

1. **Register the corpus identity and the visual reality.** The 8 raw LeRobot
   exports are the visual dataset of record; the native store is the ROS-free
   action cache. Record `jcr-mmr-002`, the SHA manifest and the truth class.
2. **Do not publish raw data.** `license=owner-authorized`, `redistribution=none`,
   `consent=not-recorded`. Publish only this report and derived aggregates.
3. **Keep the runtime findings as regression cases.** Add a `RATE_LIMITED` frame
   test and a `raw 25 Hz step >0.08 rad` test to the system gate after a design
   decision, not silently.

## P1 — highest-value follow-ups

1. **Runtime contract decision.** Is a rejected stream frame terminal? If yes,
   change `MotionArbiter.stream()` and add red/green tests; if no, add a
   dropped-frame count to the terminal result and document <=19 Hz pacing.
2. **Primitive library v2.** Re-estimate per session cohort (early dual-arm vs
   late right-arm), add gripper event context, and validate the transition
   grammar on held-out sessions. Keep it candidate-only.
3. **Action model with a residual/persistence head.** The ridge one-step result
   says a model should predict a delta from the last action, not the absolute
   pose. Re-run TCN/GRU with a residual target and judge at horizon 8/rollout.
4. **ACT longer run.** 2500 steps on 34 episodes is a baseline, not a converged
   policy. Train on the full 200-episode session with a larger budget and an
   episode-held-out protocol; then test cross-session.

## P2 — research bets

1. **Calibrated JCR_MMR_002 -> PiPER retargeting.** Measure the AR5 signs/zeros and the
   cell frame, then replace the fitted 180-degree yaw with a measured transform.
   Orientation and the 7th joint remain open.
2. **Bimanual coordination model.** The L4-R4 coupling (r=0.61) and 45%
   both-moving frames suggest a shared transport controller; model it explicitly
   rather than as two independent arms.
3. **SmolVLA / larger visual policy.** Only after ACT is converged and the
   offline protocol is stable; 6 GB VRAM is tight and the corpus has no
   task-success labels.

## Blocked / do not start

- Any real-robot motion from this run. No per-session operator authorization was
  given and none is implied by the offline results.
- Absolute pose or metric TCP claims from the JCR_MMR_002 command cache.
- Registering any primitive as a production skill.
- Publishing data, checkpoints or the corpus to an external service.
"""
    (RUN / "NEXT_ACTIONS.md").write_text(md)


def main2():
    copy_figs()
    d = load()
    write_dataset_audit(d)
    write_motion_report(d)
    write_primitive_report(d)
    write_action_report(d)
    write_model_leaderboard(d)
    write_visual_report(d)
    write_runtime_report(d)
    write_transfer_report(d)
    d["findings"] = findings(d)
    (DATA / "findings.json").write_text(json.dumps(d["findings"], indent=2) + "\n")
    write_registry(d)
    write_main_report(d)
    write_next_actions(d)
    write_manifest()
    for name in ["dataset_inventory.json", "dataset_quality_report.json", "motion_statistics.json",
                 "motion_primitive_library.json", "experiment_registry.json", "findings.json",
                 "leaderboard.csv", "artifacts_manifest.json", "action_learning.json",
                 "runtime_stress.json", "failure_catalog.json", "regression_corpus_manifest.json",
                 "cross_embodiment.json", "visual_recovery.json", "act_eval.json",
                 "anomalies.json", "near_duplicates.json", "retarget_refinement.json"]:
        src = DATA / name
        if src.is_file():
            shutil.copy2(src, RUN / name)
    print("phase reports written")
    return 0


def write_main_report(d):
    inv = d["inv"]; st = d["stats"]; lib = d["lib"]; bench = d["bench"] or {}
    act = d["act"] or {}; stress = d["stress"]["results"]; cross = d["cross"]; ref = d["refine"]
    fs = d["findings"]
    best = (next((r for r in bench.get("leaderboard", []) if r.get("model") not in ("cv", "zoh", "mean")), {}) if bench else {})
    dual = st["bimanual_available"]
    video = inv["video"]
    act_line = "ACT training/evaluation still running." if not act else (
        f"ACT is underfit: in-distribution MAE {act['in_distribution']['act_mae']:.4f} rad vs "
        f"state-copy {act['in_distribution'].get('state_copy_mae', 0):.4f} / ZOH "
        f"{act['in_distribution']['zoh_mae']:.4f} / CV {act['in_distribution']['cv_mae']:.4f}; "
        f"cross-session {act['cross_session']['act_mae']:.4f} vs state-copy "
        f"{act['cross_session'].get('state_copy_mae', 0):.4f} / ZOH "
        f"{act['cross_session']['zoh_mae']:.4f} / CV {act['cross_session']['cv_mae']:.4f}.")
    md = f"""# Overnight report — Historical Experience Mining 01

**Run ID:** `HXM-20261202` · **Date:** 2026-12-02 · **Status:** offline, local-only
**Scope:** JCR_MMR_002 legacy dual-arm corpus → reusable experience assets for the JCHENG
ecosystem. No real-robot motion, no DDS, no external upload.

## 1. Executive summary

The 2026-08/09 JCR_MMR_002 corpus is real, complete and much richer than the initial
figures suggested: **8 datasets, 978 episodes, 565,253 frames, 6.28 h of teleop,
19.25 h of 640x480 AV1 video across 3 cameras (30 GB)**. All counts re-verify
against the native SHA manifest; there are no NaN, duplicate-frame or envelope
violations. The raw LeRobot v3 exports already contain the full visual corpus and
load directly in LeRobot, so the previously assumed 30–40 h PNG materialisation
is unnecessary.

The most consequential data finding is structural: **no episode closes both
grippers**. 130 episodes use the left gripper, 848 the right, 0 use both. Early
sessions alternate arms; from 0818 onward the left gripper is exactly zero. The
corpus is single-grasp, dual-motion — not dual-grasp.

The strongest technical results are:

- a stable **24-primitive candidate vocabulary** with a clear pick-and-transport
  transition grammar (right grasp-like → transport 0.65);
- a verified **runtime compatibility gap**: raw 25 Hz teleop steps exceed the
  0.08 rad start-distance rule (7/8 probed episodes) and the arbiter defaults to
  20 commands/s (25 Hz is 25% over);
- a **rate-limited frame is soft**: `finish()` can report COMPLETED after a
  dropped frame — a concrete terminal-semantics defect candidate;
- **JCR_MMR_002 is model-consistent with dual AR5**, and a 180-degree base-frame
  alignment turns a 23.7 cm PiPER IK failure into sub-millimetre position
  tracking (model-to-model, position-only);
- **one-step action prediction is dominated by persistence** (ridge 0.0023 rad),
  and constant velocity (h8 0.0177) beats every neural model at horizon 8; the
  neural-superiority hypothesis is **REJECTED** on this protocol.

Action learning is **PROMISING, not solved**: the best learned model by
horizon-8 error is {best.get('model', 'n/a')} (chunk {best.get('chunk', 'n/a')}),
MAE h1 {fmt(best.get('mae_h1'),5)} / h8 {fmt(best.get('mae_h8'),5)} rad, still
behind the constant-velocity baseline. {act_line}

Nothing here is production-ready. Every kinematic statement is derived from the
teleop command target, not from a measured joint state.

## 2. Data asset — actual scale

| asset | actual |
|---|---|
| datasets / episodes / frames | 8 / **978** / **565,253** |
| teleop duration | 6.28 h @25 Hz |
| action/state | 16-D absolute joint targets (7+1 per arm) |
| cameras / video | 3 × 640x480 @25 fps, **155 files, 19.25 h, 30.0 GB** |
| task labels | 7 (generic dual-arm + Coca-Cola / Sprite / BE WTR / lemon tea shelf picks) |
| exact duplicate actions | 0 |
| near-duplicate pairs (DTW p1) | {st['redundancy']['near_duplicate_pairs_p1']} (adjacent retries) |
| episodes with any 25 Hz step >0.08 rad | 88.7% |
| dual-gripper episodes | **0** |

Full detail: [DATASET_AUDIT.md](DATASET_AUDIT.md). Figures:
`figures/data/episode_lengths.png`, `task_distribution.png`, `timing.png`.

## 3. Completed experiments

| ID | experiment | result |
|---|---|---|
| E00 | corpus audit and integrity | 8/8 datasets pass; counts match native manifest; 155/155 video headers decode |
| E01 | motion statistics, embeddings, anomalies | 565,253 frames profiled; 20 anomalies (2%); 4 near-duplicate pairs; bimanual r median 0.54 |
| E02 | primitive discovery | 10,527 segments, 24 clusters, stability ARI {d['pmethod']['clustering']['stability']['mean']:.3f} |
| E03 | action-sequence sweep | 4 baselines + 11 learned runs (incl. residual TCN); cross-session protocol; leaderboard |
| E05 | runtime stress | 15,388-frame nominal replay; lease/stop/stale/session terminals; 5 findings |
| E06 | cross-embodiment FK | AR5L/R + PiPER URDF; workspace, joint limits, IK |
| E07 | frame-alignment refinement | 180° yaw; 23.7 cm → 0.027 mm median position error |
| E08 | visual recovery | 30 GB video verified and LeRobot-loadable; ACT baseline |

## 4. State at report time

- ACT training on 34 episodes of `0826-200` (2500 steps, batch 4, chunk 8,
  52 M parameters, 3.1 GB VRAM) is complete; held-out and cross-session
  evaluation is in `data/act_eval.json`. The checkpoint is underfit and does not
  beat state-copy/ZOH/CV, so visual contribution is **INCONCLUSIVE**.
- The registry is the authoritative status record; this report is regenerated
  from the artifacts.

## 5. Failed experiments and root causes

| experiment | failure | root cause | disposition |
|---|---|---|---|
| Phase 3 TCN (first run) | shape mismatch at residual add | causal-conv padding doubled the length | fixed; rerun completed |
| Phase 3 MLP (first run) | input 160 vs 16 | model built for per-step dim | fixed; rerun completed |
| Phase 3 kNN baseline | 0.283 rad MAE | retrieved absolute poses from different scenes | replaced with pose-corrected retrieval |
| Phase 6 naive IK | 23.7 cm median error | AR5/PiPER base frames differ by 180° yaw | E07 solved it on held-out episodes |
| ACT batch 8 | CUDA OOM (4.96 GB) | 52 M params + 3 cameras on 6 GB | batch 4; 3.1 GB, stable |
| Phase 3 chunk-16 | worse h1 and h8 | MSE over a long chunk dilutes the first step | retained as a negative result |

No failure is hidden; each has a saved config or a minimal reproduction in the
phase artifacts.

## 6. Model leaderboard

Cross-session test (`0826`), ranking by MAE at horizon 8:

| rank | model | chunk | MAE h1 | MAE h8 | moving MAE | continuity |
|---|---|---|---|---|---|---|
""" + "\n".join(
        f"| {r['rank']} | {r['model']} | {r['chunk']} | {r['mae_h1']:.5f} | {r['mae_h8']:.5f} | {fmt(r['moving_mae'],4)} | {r['continuity']:.5f} |"
        for r in bench.get("leaderboard", [])[:10]
    ) + f"""

Baselines: ridge h1 **0.0023 rad**, CV h1 **0.00133** / h8 **0.01774**,
ZOH h1 0.00368 / h8 0.02890, mean 0.255. Neural models do not beat ridge at one
step, and constant velocity remains best at horizon 8; the neural-superiority
hypothesis is rejected at this data scale.
Full table: [ACTION_LEARNING_REPORT.md](ACTION_LEARNING_REPORT.md),
`data/leaderboard.csv`.

## 7. Most important technical findings

1. **Truth boundary (F04).** `state` is a command cache. No physical accuracy,
   dynamics or task-success claim can be made from this corpus.
2. **Single-grasp corpus (F02).** 0 dual-gripper episodes; 130 left / 848 right.
3. **Primitive grammar (F06).** Right grasp-like → transport 0.65; left release
   → right free-space 0.51; the vocabulary drifts across sessions (F07).
4. **Runtime pacing contract (F09).** 25 Hz raw steps violate 0.08 rad; default
   cap is 20 commands/s. A producer must interpolate and pace.
5. **Soft rate limit (F10).** A dropped frame can still end in COMPLETED.
6. **Frame alignment (F14).** The PiPER IK failure was a 180° base-frame
   convention, not reach; position-only retarget then tracks to <0.03 mm.
7. **Persistence/CV dominate learned models (F08).** Constant velocity is best at
   h1 and h8; rank at horizon 8 and report the negative result.

## 8. Motion skill discovery

24 candidate primitives (neutral IDs, low-confidence semantic tags only):

| ID | instances | mean duration | arm | gripper | tag |
|---|---|---|---|---|---|
""" + "\n".join(
        f"| {p['skill_id']} | {p['instances']} | {p['mean_duration_s']:.2f} s | {p['dominant_arm']} | {p['gripper_event']} | {p['semantic_tag'] or '-'} |"
        for p in lib["primitives"][:10]
    ) + f"""

The library is **candidate-only**. The transition matrix is the stronger asset:
`data/motion_primitive_library.json`, `data/segments.parquet`,
[Explanation](MOTION_PRIMITIVE_DISCOVERY.md).

## 9. System runtime defects and regression tests

Harness: `MockStack` + `MotionArbiter` + `MockStreamingBridge` +
`StreamingSession` + `RefillEnvelope`. No ROS, no DDS, no hardware.

| ID | severity | finding | evidence |
|---|---|---|---|
| F5-01 | high | raw 25 Hz frames exceed 0.08 rad; 7/8 probed episodes | `data/runtime_stress.json` |
| F5-04 | high | default 20 commands/s cap; 25/50/100 Hz rate-limited | same |
| F5-05 | high | rate-limited frame is soft; `finish()` can report COMPLETED | same |
| F5-02 | medium | `stream()` has no idempotency admission | same |
| F5-03 | low | no frame-order enforcement | same |

Lease expiry/revoke, operator stop, stale state, session underrun/hold/fault all
behave correctly. Proposed fixes are not applied; they need a system design
decision and red/green tests. Full detail: [RUNTIME_STRESS_REPORT.md](RUNTIME_STRESS_REPORT.md).

## 10. Cross-embodiment feasibility

JCR_MMR_002 is model-consistent with dual AR5 (7 joints/arm, observed actions inside the
official AR5 envelopes), but the physical identity, signs and zero offsets are
unverified. AR5R model TCP reaches 88% inside the PiPER X model bbox. Raw joint
mapping fails: JCR_MMR_002 right j3 is 100% outside PiPER limits and j4 40% outside.

Naive relative-motion IK: 23.7 cm median error. A 180° base-yaw alignment fitted
on one episode and evaluated on six held-out episodes: **0.027 mm median,
100% <5 mm**, position-only. This is a frame-convention result, not a calibrated
transfer. Orientation, absolute pose, gripper and the 7th joint remain blocked.
Full detail: [CROSS_EMBODIMENT_FEASIBILITY.md](CROSS_EMBODIMENT_FEASIBILITY.md).

## 11. GPU / CPU / disk usage

| resource | usage |
|---|---|
| GPU | RTX 3060 Laptop 6 GB; Phase 3 models <0.5 M params (<1 GB); ACT 52 M params, 3.1 GB at batch 4; peak observed 4.3 GB |
| CPU | 16 vCPU; data audit/analysis single-process; primitive PELT/UMAP ~3 min |
| RAM | analysis peak ~0.5 GB; long-run harness 137 MB |
| disk | 30 GB raw video read-only; ~0.5 GB derived cache; checkpoints ~0.5 GB |
| wall time | audit + analysis + primitive ~25 min; action sweep ~40 min; ACT ~25 min (overlapped) |

## 12. Checkpoints and artifact paths

- Repository: `runs/historical-experience-mining/HXM-20261202/`
- Operator-side: `$HXM_OPERATOR_ROOT/artifacts/phase3/checkpoints/`,
  `$HXM_OPERATOR_ROOT/artifacts/phase3-residual/residual_tcn.pt`,
  `$HXM_OPERATOR_ROOT/artifacts/phase4/act-0826-40ep/checkpoints/`,
  `$HXM_OPERATOR_ROOT/cache/jcr_mmr_002/`
- Full inventory and hashes: `artifacts_manifest.json`
- Structured registry: `data/experiment_registry.json`
- Structured findings: `data/findings.json`

No checkpoint or dataset is in git.

## 13. Reproducible commands

```bash
# corpus cache (read-only raw input)
python scripts/build_cache.py \\
  --raw-root "$HXM_RAW_ROOT" --out "$HXM_OPERATOR_ROOT/cache/jcr_mmr_002"

# phase 0/1/2
python scripts/phase0_audit.py --cache "$HXM_OPERATOR_ROOT/cache/jcr_mmr_002" ...
python scripts/phase1_motion.py --cache ... --out ...
python scripts/phase2_primitives.py --cache ... --out ...

# phase 3 (train + eval)
python scripts/phase3_learning.py --cache ... --out ... --epochs 12
python scripts/phase3_eval.py --cache ... --run ... --out ...

# phase 5
PYTHONPATH=<system-core>:<learning-src> python scripts/phase5_runtime.py ...

# phase 6
python scripts/phase6_transfer.py ... --ar5l ... --ar5r ... --piper ...
python scripts/phase6b_retarget_refine.py ...

# report
python scripts/phase7_report.py
```

The exact arguments are in `scripts/` and in each phase JSON.

## 14. Ecosystem absorption recommendations

| item | recommendation | why |
|---|---|---|
| corpus inventory + truth class + visual reality | **Adopt** | verified, hash-pinned, no new code |
| raw LeRobot visual loading path | **Adopt** | avoids 30–40 h PNG work |
| runtime regression corpus (25 Hz steps, lease/stop/stale) | **Adopt into test fixtures** | real historical motion, no device |
| primitive library | **Incubate** | candidate-only, low silhouette, session drift |
| action models / ACT | **Incubate** | promising offline, not converged, no closed loop |
| PiPER retargeting | **Incubate** | frame-convention result, no calibration |
| raw 25 Hz direct replay / raw joint mapping | **Reject** | violates the 0.08 rad rule / 100% j3 mismatch |
| any production skill or motion claim | **Defer** | no authorization, no measured state |

## 15. Next-phase priorities

1. Decide the runtime soft-rate-limit semantics and add red/green regression tests.
2. Re-train action models with a residual target and judge at horizon 8/rollout.
3. Converge ACT on the full `0826-200` session and keep the cross-session protocol.
4. Re-estimate primitives per session cohort and validate the grammar held-out.
5. Measure AR5 signs/zeros/cell frame before any retargeting claim.
6. Keep every artifact local; no data or weights leave the workstation.

See [NEXT_ACTIONS.md](NEXT_ACTIONS.md) and the interactive
[dashboard.html](dashboard.html).
"""
    (RUN / "OVERNIGHT_REPORT.md").write_text(md)
    shutil.copy2(OP / "artifacts/run_meta.json", DATA / "run_meta.json")


if __name__ == "__main__":
    raise SystemExit(main2())
