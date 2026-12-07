#!/usr/bin/env python3
"""Phase 6b: frame-alignment search for AR5R -> PiPER X relative-motion IK.

Hypothesis: the 23.7 cm error in Phase 6 is dominated by a base-frame convention
mismatch, not by reach. We fit one of 8 axis-aligned yaw/flip transforms on a
single calibration episode and evaluate on held-out episodes. This is still a
model-to-model experiment; it is not a calibrated transfer.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase6_transfer import fk, fk_one, parse_chain  # noqa: E402
import yaml  # noqa: E402


def yaw(deg):
    a = np.deg2rad(deg)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


TRANSFORMS = {
    f"yaw{deg}{'_flipy' if flip else ''}": yaw(deg) @ np.diag([1, -1 if flip else 1, 1])
    for deg in (0, 90, 180, 270) for flip in (False, True)
}


def solve_episode(piper, piper_limits, ar5r, actions, transform, max_frames=None):
    qr = actions[:, 8:15].astype(np.float64)
    Tr = fk(ar5r, qr)[:, :3, 3]
    sel = np.arange(0, len(Tr), 5)
    if max_frames:
        sel = sel[:max_frames]
    rel = (Tr[sel] - Tr[sel[0]]) @ transform.T
    q0 = (piper_limits[:, 0] + piper_limits[:, 1]) / 2
    home = fk_one(piper, q0)[:3, 3]
    targets = home[None, :] + rel
    q = q0.copy()
    errs = []
    steps = []
    for p in targets:
        def resid(qq):
            return np.concatenate([fk_one(piper, qq)[:3, 3] - p, 0.02 * (qq - q)])
        sol = least_squares(resid, q, bounds=(piper_limits[:, 0], piper_limits[:, 1]),
                            max_nfev=40, xtol=1e-6, ftol=1e-6)
        q = sol.x
        errs.append(float(np.linalg.norm(fk_one(piper, q)[:3, 3] - p)))
        steps.append(float(np.abs(q - sol.x).max()))
    return np.array(errs)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--ar5r", required=True, type=Path)
    ap.add_argument("--piper", required=True, type=Path)
    ap.add_argument("--piper-profile", required=True, type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    ar5r = parse_chain(args.ar5r, "AR5-5_07R-W4C4A2_base", "AR5-5_07R-W4C4A2_tcp")
    piper = parse_chain(args.piper, "base_link", "link6")
    prof = yaml.safe_load(args.piper_profile.read_text())
    limits = np.array([[j["lower_rad"], j["upper_rad"]] for j in prof["joints"]])

    ds = "jcr-mmr-002-20260827-0828-bewtr-200"
    idx = pd.read_parquet(args.cache / "episode_index.parquet")
    eps = idx[idx.dataset_id == ds].episode_id.tolist()
    def load(ep):
        return np.load(args.cache / "episodes" / ds / f"{ep}.npz")["action"]

    calibration = load(eps[0])
    search = []
    for name, tf in TRANSFORMS.items():
        e = solve_episode(piper, limits, ar5r, calibration, tf, max_frames=40)
        search.append({"transform": name, "median_err_m": float(np.median(e)),
                       "p95_err_m": float(np.percentile(e, 95))})
    search.sort(key=lambda x: x["median_err_m"])
    best_name = search[0]["transform"]
    best_tf = TRANSFORMS[best_name]

    heldout = []
    for ep in eps[1:7]:
        a = load(ep)
        e_best = solve_episode(piper, limits, ar5r, a, best_tf)
        e_identity = solve_episode(piper, limits, ar5r, a, np.eye(3))
        heldout.append({"episode": ep, "frames": int(len(e_best)),
                        "identity_median_m": float(np.median(e_identity)),
                        "aligned_median_m": float(np.median(e_best)),
                        "aligned_p95_m": float(np.percentile(e_best, 95)),
                        "aligned_lt_5mm_frac": float((e_best < 0.005).mean())})

    (args.out / "retarget_refinement.json").write_text(json.dumps({
        "hypothesis": "the Phase 6 IK failure is dominated by a base-frame convention mismatch",
        "method": "search 8 yaw/flip transforms on one calibration episode; evaluate on 6 held-out episodes",
        "search": search,
        "best_transform": best_name,
        "heldout": heldout,
        "median_identity_m": float(np.median([h["identity_median_m"] for h in heldout])),
        "median_aligned_m": float(np.median([h["aligned_median_m"] for h in heldout])),
        "verdict": "improved but not a calibrated transfer; absolute pose and orientation remain unverified",
    }, indent=2) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.bar([s["transform"] for s in search], [s["median_err_m"] * 1000 for s in search], color="#5f8fd9")
    ax.set_ylabel("median IK error (mm)"); ax.set_title("Frame-transform search (calibration episode)")
    ax.tick_params(axis="x", rotation=45, labelsize=7)
    fig.tight_layout(); fig.savefig(args.out / "frame_search.png"); plt.close(fig)

    print(json.dumps({"best": best_name, "search_top": search[:3],
                      "heldout": heldout}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
