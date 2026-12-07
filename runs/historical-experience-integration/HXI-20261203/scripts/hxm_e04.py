#!/usr/bin/env python3
"""HXM-E04: SE(3) retargeting, continuous IK, workspace and bimanual geometry.

All results are model-based: the JCR_MMR_002 joint signs/zeros and the AR5 identity are
unverified, and the 180-degree base-yaw alignment is a hypothesis fitted on one
episode, not a calibration. No real robot is used.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "historical-experience-mining" / "HXM-20261202" / "scripts"))
from phase6_transfer import fk, fk_one, parse_chain  # noqa: E402

YAW180 = np.diag([-1.0, -1.0, 1.0])


def pose_targets(ar5r, actions):
    T = fk(ar5r, actions[:, 8:15].astype(float))
    return T[:, :3, 3], T[:, :3, :3]


def solve_pose(piper, limits, pos, R, q0, vel_limit=1.5, dt=0.2):
    q = np.asarray(q0, dtype=float).copy()
    errs_p, errs_r, steps, vel_viol = [], [], [], 0
    for p, Rt in zip(pos, R):
        def resid(qq):
            T = fk_one(piper, qq)
            ep = T[:3, 3] - p
            er = Rotation.from_matrix(T[:3, :3] @ Rt.T).as_rotvec()
            return np.concatenate([ep * 10.0, er, 0.02 * (qq - q)])
        sol = least_squares(resid, q, bounds=(limits[:, 0], limits[:, 1]), max_nfev=80, xtol=1e-7, ftol=1e-7)
        qn = sol.x
        T = fk_one(piper, qn)
        errs_p.append(float(np.linalg.norm(T[:3, 3] - p)))
        errs_r.append(float(np.linalg.norm(Rotation.from_matrix(T[:3, :3] @ Rt.T).as_rotvec())))
        step = float(np.abs(qn - q).max())
        steps.append(step)
        if step / dt > vel_limit:
            vel_viol += 1
        q = qn
    return np.array(errs_p), np.array(errs_r), np.array(steps), vel_viol


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--figdir", required=True, type=Path)
    ap.add_argument("--ar5l", required=True, type=Path)
    ap.add_argument("--ar5r", required=True, type=Path)
    ap.add_argument("--piper", required=True, type=Path)
    ap.add_argument("--piper-profile", required=True, type=Path)
    ap.add_argument("--library", required=True, type=Path)
    ap.add_argument("--refinement", required=True, type=Path)
    args = ap.parse_args(); args.out.mkdir(parents=True, exist_ok=True); args.figdir.mkdir(parents=True, exist_ok=True)

    ar5l = parse_chain(args.ar5l, "AR5-5_07L-W4C4A2_base", "AR5-5_07L-W4C4A2_tcp")
    ar5r = parse_chain(args.ar5r, "AR5-5_07R-W4C4A2_base", "AR5-5_07R-W4C4A2_tcp")
    piper = parse_chain(args.piper, "base_link", "link6")
    prof = yaml.safe_load(args.piper_profile.read_text())
    limits = np.array([[j["lower_rad"], j["upper_rad"]] for j in prof["joints"]])
    ds = "jcr-mmr-002-20260827-0828-bewtr-200"
    idx = pd.read_parquet(args.cache / "episode_index.parquet")
    eps = idx[idx.dataset_id == ds].episode_id.tolist()

    # calibration episode 0 selects the yaw transform; held-out 1..6
    def load(ep):
        return np.load(args.cache / "episodes" / ds / f"{ep}.npz")["action"]

    cal = load(eps[0]); pos, R = pose_targets(ar5r, cal)
    sel = np.arange(0, len(pos), 5)[:40]
    q0 = (limits[:, 0] + limits[:, 1]) / 2
    best = None
    for deg in (0, 90, 180, 270):
        a = np.deg2rad(deg)
        tf = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        # calibrate with the position-only error of the first frame set
        p = pos[sel] @ tf.T
        R2 = np.einsum("ij,njk->nik", tf, R[sel])
        home = fk_one(piper, q0)[:3, 3]
        errs, _, _, _ = solve_pose(piper, limits, home + (p - p[0]), R2, q0, dt=0.2)
        med = float(np.median(errs))
        if best is None or med < best[1]:
            best = (tf, med, deg)
    tf, cal_err, deg = best
    held = []
    for ep in eps[1:7]:
        a = load(ep); p, Rr = pose_targets(ar5r, a)
        s = np.arange(0, len(p), 5)
        home = fk_one(piper, q0)[:3, 3]
        p2 = p[s] @ tf.T; R2 = np.einsum("ij,njk->nik", tf, Rr[s])
        ep_err, r_err, steps, vv = solve_pose(piper, limits, home + (p2 - p2[0]), R2, q0, dt=0.2)
        held.append({"episode": ep, "frames": int(len(s)),
                     "pos_err_m_p50": float(np.median(ep_err)), "pos_err_m_p95": float(np.percentile(ep_err, 95)),
                     "rot_err_deg_p50": float(np.degrees(np.median(r_err))),
                     "rot_err_deg_p95": float(np.degrees(np.percentile(r_err, 95))),
                     "pose_success_5mm_2deg": float(((ep_err < 0.005) & (r_err < np.deg2rad(2))).mean()),
                     "max_step_rad": float(steps.max()), "velocity_violation_frames": int(vv)})
    pose_summary = {
        "base_transform_deg": int(deg), "calibration_position_error_m": cal_err,
        "heldout": held,
        "median_pos_err_m": float(np.median([h["pos_err_m_p50"] for h in held])),
        "median_rot_err_deg": float(np.median([h["rot_err_deg_p50"] for h in held])),
        "mean_success_5mm_2deg": float(np.mean([h["pose_success_5mm_2deg"] for h in held])),
        "velocity_violation_frames": int(sum(h["velocity_violation_frames"] for h in held)),
    }

    # bimanual relative pose from AR5 FK
    rel_rows = []
    for ep in eps[:20]:
        a = load(ep)
        Tl = fk(ar5l, a[:, :7].astype(float)); Tr = fk(ar5r, a[:, 8:15].astype(float))
        for i in range(0, len(a), 10):
            Rel = np.linalg.inv(Tl[i]) @ Tr[i]
            ang = Rotation.from_matrix(Rel[:3, :3]).magnitude()
            rel_rows.append({"episode": ep, "frame": int(i), "distance_m": float(np.linalg.norm(Rel[:3, 3])),
                             "relative_angle_rad": float(ang)})
    biman = pd.DataFrame(rel_rows)
    bimanual = {"samples": len(biman),
                "distance_m_p50": float(biman.distance_m.median()),
                "distance_m_p95": float(biman.distance_m.quantile(0.95)),
                "relative_angle_deg_p50": float(np.degrees(biman.relative_angle_rad.median())),
                "relative_angle_deg_p95": float(np.degrees(biman.relative_angle_rad.quantile(0.95)))}

    # orientation variation in the right-arm task
    a = load(eps[1]); _, Rr = pose_targets(ar5r, a)
    ang = [np.linalg.norm(Rotation.from_matrix(Rr[i] @ Rr[0].T).as_rotvec()) for i in range(0, len(Rr), 5)]
    orientation = {"samples": len(ang), "variation_deg_p50": float(np.degrees(np.median(ang))),
                   "variation_deg_p95": float(np.degrees(np.percentile(ang, 95))),
                   "variation_deg_max": float(np.degrees(np.max(ang)))}

    lib = json.loads(args.library.read_text())
    subskills = []
    for p in lib["primitives"]:
        arm = p["dominant_arm"]
        subskills.append({"skill_id": p["skill_id"], "arm": arm,
                          "single_arm_subskill": arm in ("left", "right"),
                          "target": "AR5L" if arm == "left" else ("PiPER X / AR5R" if arm == "right" else "dual-arm only"),
                          "transfer_status": "model-only" if arm == "right" else "blocked"})
    result = {
        "schema": "jcheng.hxm.cross-embodiment-se3.v1",
        "truth": "URDF model poses; JCR_MMR_002 signs/zeros and AR5 identity unverified; no real robot",
        "base_frame": {"hypothesis": f"yaw {deg} deg", "source": "fitted on one calibration episode",
                       "calibrated": False},
        "pose_ik": pose_summary,
        "orientation_variation": orientation,
        "bimanual_relative_pose": bimanual,
        "single_arm_subskills": subskills,
        "collision": {"status": "BLOCKED",
                      "reason": "URDF collision meshes were not loaded into a verified collision checker; no sphere proxy is claimed",
                      "self_collision_evaluated": False, "environment_collision_evaluated": False},
        "workspace": {"covered_by_pose_ik": pose_summary["mean_success_5mm_2deg"]},
    }
    (args.out / "cross_embodiment_se3.json").write_text(json.dumps(result, indent=2) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.hist([h["pos_err_m_p50"] * 1000 for h in held], bins=8, color="#5f8fd9")
    ax.set_xlabel("median position error (mm)"); ax.set_title("SE(3) retarget held-out episodes")
    fig.tight_layout(); fig.savefig(args.figdir / "se3_position_error.png"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.hist([h["rot_err_deg_p50"] for h in held], bins=8, color="#d98f5f")
    ax.set_xlabel("median orientation error (deg)"); ax.set_title("SE(3) retarget orientation error")
    fig.tight_layout(); fig.savefig(args.figdir / "se3_orientation_error.png"); plt.close(fig)
    print(json.dumps({"base_deg": deg, "pose_ik": {k: pose_summary[k] for k in
                      ["median_pos_err_m", "median_rot_err_deg", "mean_success_5mm_2deg"]},
                      "orientation": orientation, "bimanual": bimanual}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
