#!/usr/bin/env python3
"""Phase 6: cross-embodiment transfer feasibility (offline, model-based).

JCR_MMR_002 is recorded as a dual 7-DoF arm platform; the learning profile names it
"JCR_MMR_002 dual AR5". The official AR5L/AR5R URDFs and the PiPER X URDF are parsed
locally. No joint sign, zero offset or cell calibration is verified, so every
pose here is a *model* pose, not a measured TCP and not a calibrated transfer.
"""

from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import least_squares

CANONICAL = [
    "left_joint1", "left_joint2", "left_joint3", "left_joint4",
    "left_joint5", "left_joint6", "left_joint7", "left_gripper",
    "right_joint1", "right_joint2", "right_joint3", "right_joint4",
    "right_joint5", "right_joint6", "right_joint7", "right_gripper",
]


def rpy_matrix(rpy):
    r, p, y = rpy
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def rodrigues(axis, q):
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    q = np.asarray(q, dtype=float)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    n = q.shape[0]
    R = np.tile(np.eye(3), (n, 1, 1))
    s = np.sin(q)[:, None, None]
    c = np.cos(q)[:, None, None]
    R = R + s * K[None] + (1 - c) * (K @ K)[None]
    return R


def parse_chain(urdf: Path, base: str, tip: str):
    root = ET.parse(urdf).getroot()
    by_child = {}
    for j in root.findall("joint"):
        child = j.find("child").get("link")
        parent = j.find("parent").get("link")
        origin = j.find("origin")
        xyz = [float(v) for v in (origin.get("xyz", "0 0 0").split() if origin is not None else [0, 0, 0])]
        rpy = [float(v) for v in (origin.get("rpy", "0 0 0").split() if origin is not None else [0, 0, 0])]
        axis_el = j.find("axis")
        axis = [float(v) for v in (axis_el.get("xyz", "0 0 1").split() if axis_el is not None else [0, 0, 1])]
        lim = j.find("limit")
        limit = None
        if lim is not None:
            limit = (float(lim.get("lower")), float(lim.get("upper")))
        by_child[child] = {"name": j.get("name"), "type": j.get("type"), "parent": parent,
                           "xyz": xyz, "rpy": rpy, "axis": axis, "limit": limit}
    chain = []
    cur = tip
    while cur != base:
        if cur not in by_child:
            raise KeyError(f"no joint to {cur}")
        j = by_child[cur]
        chain.append(j)
        cur = j["parent"]
    chain.reverse()
    return chain


def fk(chain, q):
    n = q.shape[0]
    T = np.tile(np.eye(4), (n, 1, 1))
    k = 0
    for j in chain:
        A = np.tile(np.eye(4), (n, 1, 1))
        A[:, :3, :3] = rpy_matrix(j["rpy"])
        A[:, :3, 3] = j["xyz"]
        if j["type"] in ("revolute", "continuous"):
            R = rodrigues(j["axis"], q[:, k])
            A[:, :3, :3] = A[:, :3, :3] @ R
            k += 1
        T = T @ A
    return T


def fk_one(chain, q):
    return fk(chain, np.asarray(q)[None, :])[0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--figdir", required=True, type=Path)
    ap.add_argument("--ar5l", required=True, type=Path)
    ap.add_argument("--ar5r", required=True, type=Path)
    ap.add_argument("--piper", required=True, type=Path)
    ap.add_argument("--jcr-mmr-002-profile", required=True, type=Path)
    ap.add_argument("--piper-profile", required=True, type=Path)
    ap.add_argument("--library", required=True, type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.figdir.mkdir(parents=True, exist_ok=True)

    ar5l = parse_chain(args.ar5l, "AR5-5_07L-W4C4A2_base", "AR5-5_07L-W4C4A2_tcp")
    ar5r = parse_chain(args.ar5r, "AR5-5_07R-W4C4A2_base", "AR5-5_07R-W4C4A2_tcp")
    piper = parse_chain(args.piper, "base_link", "link6")
    jcr_mmr_002 = yaml.safe_load(args.jcr_mmr_002_profile.read_text())
    piper_prof = yaml.safe_load(args.piper_profile.read_text())
    piper_limits = np.array([[j["lower_rad"], j["upper_rad"]] for j in piper_prof["joints"]])
    piper_vel = np.array([j["max_velocity_rad_s"] for j in piper_prof["joints"]])

    idx = pd.read_parquet(args.cache / "episode_index.parquet")
    rows = []
    fk_rows = []
    # sample every 3rd frame for global workspace; per-episode path on sampled episodes
    for r in idx.itertuples():
        z = np.load(args.cache / "episodes" / r.dataset_id / f"{r.episode_id}.npz")
        a = z["action"].astype(np.float64)
        ql, qr = a[:, :7], a[:, 8:15]
        Tl = fk(ar5l, ql); Tr = fk(ar5r, qr)
        pl = Tl[:, :3, 3]; pr = Tr[:, :3, 3]
        fk_rows.append(pd.DataFrame({
            "dataset_id": r.dataset_id, "episode_id": r.episode_id,
            "t": np.arange(len(a)) * 0.04,
            "lx": pl[:, 0], "ly": pl[:, 1], "lz": pl[:, 2],
            "rx": pr[:, 0], "ry": pr[:, 1], "rz": pr[:, 2],
            "lr_dist": np.linalg.norm(pl - pr, axis=1),
        }))
        rows.append({
            "dataset_id": r.dataset_id, "episode_id": r.episode_id,
            "left_path_m": float(np.linalg.norm(np.diff(pl, axis=0), axis=1).sum()),
            "right_path_m": float(np.linalg.norm(np.diff(pr, axis=0), axis=1).sum()),
            "left_z_range": [float(pl[:, 2].min()), float(pl[:, 2].max())],
            "right_z_range": [float(pr[:, 2].min()), float(pr[:, 2].max())],
            "lr_distance_median": float(np.median(np.linalg.norm(pl - pr, axis=1))),
            "lr_distance_p10_p90": [float(np.percentile(np.linalg.norm(pl - pr, axis=1), 10)),
                                    float(np.percentile(np.linalg.norm(pl - pr, axis=1), 90))],
        })
    fkdf = pd.concat(fk_rows, ignore_index=True)
    fkdf.to_parquet(args.out / "fk_tcp_trajectories.parquet", index=False)
    epdf = pd.DataFrame(rows)
    epdf.to_parquet(args.out / "fk_episode_geometry.parquet", index=False)

    # workspace of the model TCPs
    L = fkdf[["lx", "ly", "lz"]].to_numpy(); R = fkdf[["rx", "ry", "rz"]].to_numpy()
    def bbox(p):
        return {"min": p.min(axis=0).round(4).tolist(), "max": p.max(axis=0).round(4).tolist(),
                "span": (p.max(axis=0) - p.min(axis=0)).round(4).tolist(),
                "p05": np.percentile(p, 5, axis=0).round(4).tolist(),
                "p95": np.percentile(p, 95, axis=0).round(4).tolist()}
    workspace = {"left_ar5_model": bbox(L), "right_ar5_model": bbox(R)}

    # PiPER workspace by uniform joint sampling
    rng = np.random.default_rng(0)
    n = 20000
    qs = rng.uniform(piper_limits[:, 0], piper_limits[:, 1], size=(n, 6))
    P = fk(piper, qs)[:, :3, 3]
    workspace["piper_x_uniform_model"] = bbox(P)
    # fraction of AR5 right TCP points inside the PiPER joint-sampled convex-ish bbox
    lo = P.min(axis=0); hi = P.max(axis=0)
    inside = ((R >= lo) & (R <= hi)).all(axis=1)
    workspace["ar5_right_points_inside_piper_bbox_frac"] = float(inside.mean())

    # ---- joint-space compatibility --------------------------------------
    A = np.concatenate([np.load(args.cache / "episodes" / r.dataset_id / f"{r.episode_id}.npz")["action"]
                        for r in idx.itertuples()])
    q6 = A[:, 8:14].astype(np.float64)
    raw_out = ((q6 < piper_limits[:, 0]) | (q6 > piper_limits[:, 1])).mean(axis=0)
    vel = np.abs(np.diff(A[:, 8:15], axis=0)) / 0.04
    vel_out = (vel[:, :6] > piper_vel).mean(axis=0)
    j7 = A[:, 14]
    j7_path = np.abs(np.diff(j7)).sum()
    all_path = np.abs(np.diff(A[:, 8:15], axis=0)).sum()
    # affine range normalisation
    p1 = np.percentile(A[:, 8:14], 1, axis=0); p99 = np.percentile(A[:, 8:14], 99, axis=0)
    scale = (piper_limits[:, 1] - piper_limits[:, 0]) / (p99 - p1 + 1e-9)
    joint_compat = {
        "raw_jcr_mmr_002_right_j1_6_outside_piper_limits_frac": raw_out.round(4).tolist(),
        "raw_any_joint_outside_frac": float(((q6 < piper_limits[:, 0]) | (q6 > piper_limits[:, 1])).any(axis=1).mean()),
        "velocity_above_piper_profile_1p5_rad_s_frac": vel_out.round(4).tolist(),
        "velocity_above_frac_any": float((vel[:, :6] > piper_vel).any(axis=1).mean()),
        "jcr_mmr_002_j7_share_of_arm_path": float(j7_path / (all_path + 1e-9)),
        "jcr_mmr_002_j7_std_rad": float(j7.std()),
        "range_normalisation_scale": scale.round(4).tolist(),
        "piper_profile_limits": piper_limits.tolist(),
    }

    # ---- relative-motion IK retargeting (right AR5 -> PiPER X) ----------
    def ik_follow(targets, q0):
        q = np.asarray(q0, dtype=float).copy()
        errs = []
        hits = 0
        steps = []
        for p in targets:
            def resid(qq):
                return np.concatenate([fk_one(piper, qq)[:3, 3] - p, 0.02 * (qq - q)])
            sol = least_squares(resid, q, bounds=(piper_limits[:, 0], piper_limits[:, 1]),
                                max_nfev=40, xtol=1e-6, ftol=1e-6)
            qn = sol.x
            errs.append(float(np.linalg.norm(fk_one(piper, qn)[:3, 3] - p)))
            hits += int(((qn <= piper_limits[:, 0] + 1e-4) | (qn >= piper_limits[:, 1] - 1e-4)).any())
            steps.append(float(np.abs(qn - q).max()))
            q = qn
        return np.array(errs), hits, np.array(steps), q

    ik_results = []
    processed = 0
    for r in idx.itertuples():
        if r.dataset_id != "jcr-mmr-002-20260827-0828-bewtr-200":
            continue
        if processed >= 12:
            break
        z = np.load(args.cache / "episodes" / r.dataset_id / f"{r.episode_id}.npz")
        qr_all = z["action"][:, 8:15].astype(np.float64)
        Tr = fk(ar5r, qr_all)[:, :3, 3]
        sel = np.arange(0, len(Tr), 5)
        p0 = Tr[sel[0]]
        rel = Tr[sel] - p0
        # start PiPER at mid-range and keep only relative displacement
        q0 = (piper_limits[:, 0] + piper_limits[:, 1]) / 2
        home = fk_one(piper, q0)[:3, 3]
        targets = home[None, :] + rel
        errs, hits, steps, qend = ik_follow(targets, q0)
        ik_results.append({
            "episode": f"{r.dataset_id}/{r.episode_id}", "frames": int(len(sel)),
            "pos_err_m_p50": float(np.median(errs)), "pos_err_m_p95": float(np.percentile(errs, 95)),
            "pos_err_m_max": float(errs.max()),
            "converged_lt_5mm_frac": float((errs < 0.005).mean()),
            "joint_limit_hit_frames": int(hits),
            "max_step_rad": float(steps.max()),
            "max_step_rad_p95": float(np.percentile(steps, 95)),
        })
        processed += 1
    ik_summary = {
        "method": "damped least squares (scipy least_squares, 0.02 joint regulariser), position-only target, relative AR5 TCP displacement from the first frame",
        "episodes": ik_results,
        "median_pos_err_m": float(np.median([r["pos_err_m_p50"] for r in ik_results])) if ik_results else None,
        "mean_converged_lt_5mm": float(np.mean([r["converged_lt_5mm_frac"] for r in ik_results])) if ik_results else None,
        "orientation_retargeted": False,
        "caveat": "model-to-model only; JCR_MMR_002 joint signs/zero offsets and the cell calibration are unverified",
    }

    # ---- candidate skill mapping ----------------------------------------
    lib = json.loads(args.library.read_text())
    mapping = []
    for p in lib["primitives"]:
        arm = p["dominant_arm"]
        mapping.append({
            "skill_id": p["skill_id"], "dominant_arm": arm, "gripper_event": p["gripper_event"],
            "semantic_tag": p["semantic_tag"],
            "jcr_mmr_002_dual_ar5": "native",
            "ar5_single": "native" if arm in ("left", "right") else "needs both arms",
            "piper_x": "candidate (6-DoF, position-only, j7 dropped)" if arm == "right" else "not direct (wrong arm / 6-DoF)",
            "transfer_confidence": "low" if arm == "right" else "none",
            "blockers": ["unverified JCR_MMR_002 joint sign/zero", "no cell calibration", "PiPER has 6 DoF vs 7", "gripper normalised vs metric"],
        })

    # ---- documentation matrix -------------------------------------------
    matrix = {
        "jcr_mmr_002_dual_ar5": {"dof_per_arm": 7, "arms": 2, "gripper": "normalized 0..1, no metric stroke",
                          "kinematics_source": "learning profile + inferred AR5 identity (unverified)",
                          "runtime_profile": "none; learning adapter only"},
        "rokae.ar5l": {"dof": 7, "gripper": "none in the device profile", "joint_limits": "official URDF/manual",
                        "verified": False, "note": "official URDF, no unit measured"},
        "rokae.ar5r": {"dof": 7, "gripper": "none in the device profile", "joint_limits": "official URDF/manual",
                        "verified": False, "note": "official URDF, no unit measured"},
        "agilex.piper-x": {"dof": 6, "gripper": "parallel prismatic 0..0.0995 m", "joint_limits": "simulation URDF + system profile",
                            "verified": False, "note": "Orin unit partially verified; registered limits are vendor data"},
        "hiwonder.armpi-ultra": {"dof": 5, "gripper": "bus servo", "joint_limits": "vendor/site profile",
                                  "verified": False, "note": "frozen baseline; outside this transfer"},
    }

    (args.out / "cross_embodiment_feasibility.json").write_text(json.dumps({
        "schema": "jcheng.hxm.cross-embodiment.v1",
        "identity": {
            "jcr_mmr_002": "7 joints per arm from the 2026-08/09 teleop export",
            "inference": "the profile names JCR_MMR_002 'dual AR5'; joint counts and the observed envelopes are consistent with the official AR5L/AR5R URDFs, but the physical identity is NOT verified",
        },
        "truth": "all TCP poses are URDF model poses; no sign, zero-offset or cell calibration is verified",
        "workspace": workspace,
        "joint_compatibility": joint_compat,
        "ik_retargeting": ik_summary,
        "device_matrix": matrix,
        "candidate_skill_mapping": mapping,
        "blockers": [
            "JCR_MMR_002 joint sign/zero offsets and the AR5 identity are unverified",
            "no cell calibration for either arm pair",
            "PiPER X is 6-DoF and cannot reproduce a 7-DoF redundancy or orientation",
            "gripper is normalized 0..1 with no metric stroke in JCR_MMR_002, metric in PiPER",
            "no real-robot authorization for any transfer (offline only)",
        ],
    }, indent=2) + "\n")

    # ---- figures ---------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": 0.25})

    samp = fkdf.sample(min(20000, len(fkdf)), random_state=0)
    fig = plt.figure(figsize=(11, 5))
    ax = fig.add_subplot(121, projection="3d")
    ax.scatter(samp["lx"], samp["ly"], samp["lz"], s=1, alpha=0.3, label="AR5L model (JCR_MMR_002 left)")
    ax.scatter(samp["rx"], samp["ry"], samp["rz"], s=1, alpha=0.3, label="AR5R model (JCR_MMR_002 right)")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_zlabel("z (m)")
    ax.set_title("Model TCP workspace"); ax.legend(fontsize=6)
    ax2 = fig.add_subplot(122)
    ax2.scatter(R[:, 0], R[:, 2], s=1, alpha=0.2, label="AR5R (JCR_MMR_002 right)")
    ax2.scatter(P[:, 0], P[:, 2], s=1, alpha=0.2, label="PiPER X uniform")
    ax2.set_xlabel("x (m)"); ax2.set_ylabel("z (m)"); ax2.set_title("x-z projection")
    ax2.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(args.figdir / "workspace_comparison.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.bar(range(6), raw_out * 100, color="#d95f5f")
    ax.set_xticks(range(6), [f"j{i+1}" for i in range(6)])
    ax.set_ylabel("frames outside PiPER limits (%)")
    ax.set_title("Raw JCR_MMR_002 right-arm joints vs PiPER X limits")
    fig.tight_layout(); fig.savefig(args.figdir / "joint_limit_mismatch.png"); plt.close(fig)

    if ik_results:
        fig, ax = plt.subplots(figsize=(8, 3.6))
        errs = np.concatenate([np.full(1, r["pos_err_m_p50"]) for r in ik_results])
        ax.hist(errs * 1000, bins=20, color="#5f8fd9")
        ax.set_xlabel("median position error (mm)"); ax.set_ylabel("episodes")
        ax.set_title("PiPER X relative-motion IK tracking (model targets)")
        fig.tight_layout(); fig.savefig(args.figdir / "ik_error.png"); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].hist(fkdf["lr_dist"], bins=80, color="#5f8fd9")
    axes[0].set_xlabel("left-right TCP distance (m)"); axes[0].set_title("Bimanual model TCP separation")
    axes[1].bar(["j7 path share", "j7 std (rad)"], [joint_compat["jcr_mmr_002_j7_share_of_arm_path"], joint_compat["jcr_mmr_002_j7_std_rad"]],
                color=["#5f8fd9", "#d98f5f"])
    axes[1].set_title("7th-joint contribution (lost on 6-DoF PiPER)")
    fig.tight_layout(); fig.savefig(args.figdir / "bimanual_and_j7.png"); plt.close(fig)

    print(json.dumps({
        "workspace": workspace,
        "joint_compatibility": joint_compat,
        "ik": {k: ik_summary[k] for k in ["median_pos_err_m", "mean_converged_lt_5mm"]},
        "episodes": len(epdf),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
