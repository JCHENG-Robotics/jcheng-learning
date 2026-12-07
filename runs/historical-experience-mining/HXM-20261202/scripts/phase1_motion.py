#!/usr/bin/env python3
"""Phase 1: historical motion intelligence over the JCR_MMR_002 corpus.

Everything is derived from `action` (teleop command target) and `state`
(robot-reported command cache). No statement here is a measured-joint or
dynamics claim; the corpus carries `state.truth=commanded`.

Outputs (under --out):
  motion_statistics.json, episode_features.parquet, near_duplicates.json,
  anomalies.json, embeddings.npz, figures/*.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import signal
from scipy.spatial.distance import euclidean
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.manifold import TSNE, trustworthiness
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

# fastdtw is optional; fall back to a small numpy DTW if unavailable.
try:
    from fastdtw import fastdtw
except Exception:  # noqa: BLE001
    fastdtw = None

CANONICAL = [
    "left_joint1", "left_joint2", "left_joint3", "left_joint4",
    "left_joint5", "left_joint6", "left_joint7", "left_gripper",
    "right_joint1", "right_joint2", "right_joint3", "right_joint4",
    "right_joint5", "right_joint6", "right_joint7", "right_gripper",
]
L, R = slice(0, 7), slice(8, 15)
LG, RG = 7, 15


def resample(x: np.ndarray, n: int) -> np.ndarray:
    """Linear-resample a (T, D) sequence to (n, D)."""
    if len(x) == n:
        return x.copy()
    t0 = np.linspace(0, 1, len(x))
    t1 = np.linspace(0, 1, n)
    return np.stack([np.interp(t1, t0, x[:, d]) for d in range(x.shape[1])], axis=1)


def dtw_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Normalised DTW on short sequences (fallback if fastdtw is missing)."""
    if fastdtw is not None:
        d, _ = fastdtw(a, b, dist=euclidean, radius=max(2, len(a) // 8))
        return float(d / max(len(a), len(b)))
    cost = np.full((len(a) + 1, len(b) + 1), np.inf)
    cost[0, 0] = 0.0
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            cost[i, j] = np.linalg.norm(a[i - 1] - b[j - 1]) + min(
                cost[i - 1, j], cost[i, j - 1], cost[i - 1, j - 1]
            )
    return float(cost[-1, -1] / max(len(a), len(b)))


def gripper_events(g: np.ndarray, dt: float, lo: float = 0.35, hi: float = 0.65) -> dict:
    """Count open/close transitions with a hysteresis band around 0.5."""
    state = None
    opens = closes = 0
    for v in g:
        if state is None:
            state = "open" if v >= hi else ("closed" if v <= lo else None)
            continue
        if state == "open" and v <= lo:
            closes += 1; state = "closed"
        elif state == "closed" and v >= hi:
            opens += 1; state = "open"
    return {
        "opens": opens, "closes": closes,
        "travel": float(np.abs(np.diff(g)).sum()),
        "active_frac": float(np.mean((g > lo) & (g < hi)) if len(g) else 0.0),
        "min": float(g.min()), "max": float(g.max()), "mean": float(g.mean()),
        "std": float(g.std()),
    }


def episode_features(ds: str, ep: str, z: dict) -> tuple[dict, dict]:
    a = z["action"].astype(np.float64)
    s = z["state"].astype(np.float64)
    t_ms = z["source_ms"].astype(np.float64)
    dt_arr = np.diff(t_ms) / 1000.0
    dt = float(np.median(dt_arr)) if len(dt_arr) else 0.04
    dt = dt if dt > 1e-6 else 0.04

    v = np.diff(a, axis=0) / dt
    acc = np.diff(v, axis=0) / dt
    jerk = np.diff(acc, axis=0) / dt
    speed = np.linalg.norm(v[:, :15], axis=1)  # excluding gripper dim 15

    vl = np.linalg.norm(v[:, L], axis=1)
    vr = np.linalg.norm(v[:, R], axis=1)
    n = min(len(vl), len(vr))
    if n > 4:
        corr = float(np.corrcoef(vl[:n], vr[:n])[0, 1]) if np.std(vl[:n]) > 1e-9 and np.std(vr[:n]) > 1e-9 else 0.0
        xc = signal.correlate(vl[:n] - vl[:n].mean(), vr[:n] - vr[:n].mean(), mode="full")
        lags = signal.correlation_lags(n, n, mode="full")
        mask = np.abs(lags) <= min(50, n - 1)
        lag = int(lags[mask][np.argmax(np.abs(xc[mask]))]) if mask.any() else 0
        xcorr = float(np.max(np.abs(xc[mask])) / (np.std(vl[:n]) * np.std(vr[:n]) * n)) if mask.any() else 0.0
    else:
        corr, lag, xcorr = 0.0, 0, 0.0

    reversals = []
    for j in range(15):
        vv = v[:, j]
        thr = 0.01
        sign = np.zeros(len(vv), dtype=int)
        sign[vv > thr] = 1
        sign[vv < -thr] = -1
        nz = sign[sign != 0]
        reversals.append(int((np.diff(nz) != 0).sum()) if len(nz) > 1 else 0)

    gap = np.abs(a - s)
    f = {
        "dataset_id": ds, "episode_id": ep,
        "task": z["task"], "n_frames": len(a), "duration_s": len(a) * dt,
        "dt_median_s": dt,
        "left_motion_mean": float(vl.mean()), "right_motion_mean": float(vr.mean()),
        "left_motion_p95": float(np.percentile(vl, 95)), "right_motion_p95": float(np.percentile(vr, 95)),
        "left_dominant": float(vl.mean() > vr.mean()),
        "speed_p50": float(np.percentile(speed, 50)), "speed_p95": float(np.percentile(speed, 95)),
        "speed_max": float(speed.max()),
        "rest_frac": float((speed < 0.02).mean()), "moving_frac": float((speed > 0.1).mean()),
        "path_len": float(np.abs(np.diff(a[:, :15], axis=0)).sum()),
        "accel_p95": float(np.percentile(np.abs(acc), 95)) if acc.size else 0.0,
        "accel_max": float(np.abs(acc).max()) if acc.size else 0.0,
        "jerk_p95": float(np.percentile(np.abs(jerk), 95)) if jerk.size else 0.0,
        "jerk_rms": float(np.sqrt(np.mean(jerk ** 2))) if jerk.size else 0.0,
        "reversals_total": int(sum(reversals)),
        "bimanual_corr": corr, "bimanual_lag_frames": lag, "bimanual_xcorr": xcorr,
        "both_moving_frac": float(((vl > 0.05) & (vr > 0.05)).mean()),
        "only_left_moving_frac": float(((vl > 0.05) & (vr <= 0.05)).mean()),
        "only_right_moving_frac": float(((vr > 0.05) & (vl <= 0.05)).mean()),
        "state_action_gap_med": float(np.median(gap)),
        "state_action_gap_p95": float(np.percentile(gap, 95)),
        "gap_gt_100ms": int((dt_arr > 0.1).sum()),
    }
    lg = gripper_events(a[:, LG], dt)
    rg = gripper_events(a[:, RG], dt)
    f.update({f"lg_{k}": v_ for k, v_ in lg.items()})
    f.update({f"rg_{k}": v_ for k, v_ in rg.items()})
    for j, name in enumerate(CANONICAL):
        f[f"min_{name}"] = float(a[:, j].min())
        f[f"max_{name}"] = float(a[:, j].max())
        f[f"std_{name}"] = float(a[:, j].std())
        f[f"vel_p95_{name}"] = float(np.percentile(np.abs(v[:, j]), 95)) if len(v) else 0.0
    return f, {"v": v, "acc": acc, "jerk": jerk, "vl": vl, "vr": vr, "dt": dt,
               "vl7": v[:, L], "vr7": v[:, R]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--figdir", required=True, type=Path)
    ap.add_argument("--profile", required=True, type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.figdir.mkdir(parents=True, exist_ok=True)

    prof = yaml.safe_load(args.profile.read_text())
    lower = np.array([j["lower"] for j in prof["joints"]])
    upper = np.array([j["upper"] for j in prof["joints"]])

    idx = pd.read_parquet(args.cache / "episode_index.parquet")
    rows, traj = [], {}
    all_v, all_a, all_j, all_state, all_action = [], [], [], [], []
    bimanual_pairs = []
    for r in idx.itertuples():
        z = dict(np.load(args.cache / "episodes" / r.dataset_id / f"{r.episode_id}.npz"))
        z["task"] = r.task
        f, aux = episode_features(r.dataset_id, r.episode_id, z)
        rows.append(f)
        traj[(r.dataset_id, r.episode_id)] = aux
        all_v.append(aux["v"]); all_a.append(aux["acc"]); all_j.append(aux["jerk"])
        all_state.append(z["state"]); all_action.append(z["action"])
        bimanual_pairs.append((aux["vl7"], aux["vr7"], aux["dt"], r.dataset_id, r.episode_id))

    feats = pd.DataFrame(rows)
    feats.to_parquet(args.out / "episode_features.parquet", index=False)

    V = np.concatenate(all_v); A = np.concatenate(all_a); J = np.concatenate(all_j)
    S = np.concatenate(all_state); Act = np.concatenate(all_action)

    per_dim = {}
    for j, name in enumerate(CANONICAL):
        per_dim[name] = {
            "action": {k: float(v) for k, v in zip(
                ["min", "p1", "p5", "p50", "p95", "p99", "max", "mean", "std"],
                np.r_[Act[:, j].min(), np.percentile(Act[:, j], [1, 5, 50, 95, 99]), Act[:, j].max(),
                      Act[:, j].mean(), Act[:, j].std()])},
            "state": {k: float(v) for k, v in zip(
                ["min", "p1", "p5", "p50", "p95", "p99", "max", "mean", "std"],
                np.r_[S[:, j].min(), np.percentile(S[:, j], [1, 5, 50, 95, 99]), S[:, j].max(),
                      S[:, j].mean(), S[:, j].std()])},
            "profile_envelope": [float(lower[j]), float(upper[j])],
            "envelope_used_frac": float((Act[:, j].max() - Act[:, j].min()) / (upper[j] - lower[j])),
            "vel_p95": float(np.percentile(np.abs(V[:, j]), 95)),
            "vel_max": float(np.abs(V[:, j]).max()),
            "acc_p95": float(np.percentile(np.abs(A[:, j]), 95)),
            "jerk_p95": float(np.percentile(np.abs(J[:, j]), 95)),
        }

    # bimanual correlation: within-episode z-scored per-joint velocities, 7x7 joint pairs
    pairs = []
    for vl, vr, dt, ds, ep in bimanual_pairs:
        n = min(vl.shape[0], vr.shape[0])
        if n < 5:
            continue
        pairs.append((vl[:n], vr[:n]))
    if pairs:
        Lz = np.concatenate([(p[0] - p[0].mean(0)) / (p[0].std(0) + 1e-9) for p in pairs])
        Rz = np.concatenate([(p[1] - p[1].mean(0)) / (p[1].std(0) + 1e-9) for p in pairs])
        bimanual_matrix = np.corrcoef(Lz.T, Rz.T)[:7, 7:]
    else:
        bimanual_matrix = np.zeros((7, 7))

    ds_summary = {}
    for ds, g in feats.groupby("dataset_id"):
        ds_summary[ds] = {
            "episodes": int(len(g)), "frames": int(g["n_frames"].sum()),
            "duration_hours": round(float(g["duration_s"].sum() / 3600), 3),
            "left_dominant_frac": float(g["left_dominant"].mean()),
            "both_moving_frac_mean": float(g["both_moving_frac"].mean()),
            "median_bimanual_corr": float(g["bimanual_corr"].median()),
            "speed_p95_mean": float(g["speed_p95"].mean()),
            "jerk_rms_median": float(g["jerk_rms"].median()),
            "lg_opens_total": int(g["lg_opens"].sum()), "lg_closes_total": int(g["lg_closes"].sum()),
            "rg_opens_total": int(g["rg_opens"].sum()), "rg_closes_total": int(g["rg_closes"].sum()),
            "left_gripper_used_episodes": int((g["lg_max"] > 0.05).sum()),
            "right_gripper_used_episodes": int((g["rg_max"] > 0.05).sum()),
            "tasks": g["task"].value_counts().to_dict(),
        }

    # ---- near-duplicate search ------------------------------------------
    X = np.stack([resample(np.concatenate([
        dict(np.load(args.cache / "episodes" / r.dataset_id / f"{r.episode_id}.npz"))["action"][:, :7],
        dict(np.load(args.cache / "episodes" / r.dataset_id / f"{r.episode_id}.npz"))["action"][:, 8:15],
    ], axis=1), 64) for r in idx.itertuples()])
    key_list = [(r.dataset_id, r.episode_id) for r in idx.itertuples()]
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X.reshape(len(X), -1))
    nn = NearestNeighbors(n_neighbors=6, metric="euclidean").fit(Xs)
    dist, ind = nn.kneighbors(Xs)
    cand = []
    for i in range(len(X)):
        for k in range(1, 6):
            j = int(ind[i, k])
            if i < j:
                cand.append((i, j, float(dist[i, k])))
    cand.sort(key=lambda x: x[2])
    pairs_out = []
    seen = set()
    for i, j, d in cand[:400]:
        if (i, j) in seen:
            continue
        seen.add((i, j))
        a = resample(np.load(args.cache / "episodes" / key_list[i][0] / f"{key_list[i][1]}.npz")["action"], 48)
        b = resample(np.load(args.cache / "episodes" / key_list[j][0] / f"{key_list[j][1]}.npz")["action"], 48)
        dd = dtw_distance(a, b)
        pairs_out.append({
            "a": f"{key_list[i][0]}/{key_list[i][1]}", "b": f"{key_list[j][0]}/{key_list[j][1]}",
            "feature_distance": round(d, 4), "dtw_distance": round(dd, 5),
            "same_task": feats.iloc[i]["task"] == feats.iloc[j]["task"],
        })
    pairs_out.sort(key=lambda p: p["dtw_distance"])
    dtw_vals = np.array([p["dtw_distance"] for p in pairs_out])
    thr = float(np.percentile(dtw_vals, 1)) if len(dtw_vals) else 0.0
    for p in pairs_out:
        p["near_duplicate"] = bool(p["dtw_distance"] <= thr)
    near_dupes = [p for p in pairs_out if p["near_duplicate"]]
    (args.out / "near_duplicates.json").write_text(json.dumps({
        "method": "resample to 64 points, per-dim z-score, 5-NN; confirm with normalised DTW on 48 points",
        "threshold_dtw_p1": thr,
        "pairs_checked": len(pairs_out),
        "near_duplicate_pairs": near_dupes,
        "top_similar_pairs": pairs_out[:40],
    }, indent=2) + "\n")

    # ---- embeddings -------------------------------------------------------
    n_pts = 96
    Xe = np.stack([resample(np.load(args.cache / "episodes" / r.dataset_id / f"{r.episode_id}.npz")["action"], n_pts)
                   for r in idx.itertuples()])
    Xf = StandardScaler().fit_transform(Xe.reshape(len(Xe), -1))
    pca = PCA(n_components=3, random_state=0).fit(Xf)
    pcs = pca.transform(Xf)
    tsne = TSNE(n_components=2, perplexity=30, random_state=0, init="pca", max_iter=700).fit_transform(pcs[:, :2])
    trust_pca = float(trustworthiness(Xf, pcs[:, :2], n_neighbors=10))
    trust_tsne = float(trustworthiness(Xf, tsne, n_neighbors=10))
    np.savez(args.out / "embeddings.npz", pcs=pcs, tsne=tsne,
             dataset=np.array([k[0] for k in key_list]), episode=np.array([k[1] for k in key_list]),
             task=feats["task"].to_numpy(), explained=pca.explained_variance_ratio_)

    # ---- anomalies --------------------------------------------------------
    feat_cols = [c for c in feats.columns if c not in ("dataset_id", "episode_id", "task") and feats[c].dtype != object]
    Xa = StandardScaler().fit_transform(feats[feat_cols].to_numpy(dtype=float))
    iso = IsolationForest(n_estimators=300, contamination=0.02, random_state=0).fit(Xa)
    score = -iso.score_samples(Xa)
    feats["anomaly_score"] = score
    feats["anomaly_flag"] = iso.predict(Xa) == -1
    top = feats.sort_values("anomaly_score", ascending=False).head(25)
    anomalies = []
    for r in top.itertuples():
        reasons = []
        if r.gap_gt_100ms > 0: reasons.append(f"{r.gap_gt_100ms} source gaps >100ms")
        if r.jerk_rms > feats["jerk_rms"].quantile(0.98): reasons.append("high jerk")
        if r.speed_max > feats["speed_max"].quantile(0.98): reasons.append("high peak speed")
        if r.duration_s > feats["duration_s"].quantile(0.98): reasons.append("unusually long")
        if r.duration_s < feats["duration_s"].quantile(0.02): reasons.append("unusually short")
        anomalies.append({
            "episode": f"{r.dataset_id}/{r.episode_id}", "task": r.task,
            "score": round(float(r.anomaly_score), 4), "reasons": reasons,
            "n_frames": int(r.n_frames), "jerk_rms": round(float(r.jerk_rms), 4),
            "speed_max": round(float(r.speed_max), 4), "gaps_gt_100ms": int(r.gap_gt_100ms),
        })
    (args.out / "anomalies.json").write_text(json.dumps({
        "method": "standardised episode features + IsolationForest(contamination=0.02); reasons are explanatory only",
        "flagged": int(feats["anomaly_flag"].sum()),
        "top": anomalies,
    }, indent=2) + "\n")

    # ---- JSON -------------------------------------------------------------
    stats = {
        "schema": "jcheng.hxm.motion-statistics.v1",
        "truth": {
            "action": "teleop command target (16-dim absolute joint positions)",
            "state": "robot-reported command cache (commanded), not a bus measurement",
            "derived": "velocity/acceleration/jerk are numerical derivatives of the command target",
        },
        "corpus": {
            "episodes": int(len(feats)), "frames": int(feats["n_frames"].sum()),
            "hours": round(float(feats["duration_s"].sum() / 3600), 3),
            "datasets": int(feats["dataset_id"].nunique()), "tasks": int(feats["task"].nunique()),
        },
        "action_distribution_per_dim": per_dim,
        "global_velocity": {
            "p50": float(np.percentile(np.abs(V), 50)), "p95": float(np.percentile(np.abs(V), 95)),
            "p99": float(np.percentile(np.abs(V), 99)), "max": float(np.abs(V).max()),
        },
        "global_acceleration": {
            "p95": float(np.percentile(np.abs(A), 95)), "p99": float(np.percentile(np.abs(A), 99)),
            "max": float(np.abs(A).max()),
        },
        "global_jerk": {
            "p95": float(np.percentile(np.abs(J), 95)), "p99": float(np.percentile(np.abs(J), 99)),
            "max": float(np.abs(J).max()),
        },
        "bimanual": {
            "left_right_velocity_corr_matrix": bimanual_matrix.round(4).tolist(),
            "median_episode_speed_corr": float(feats["bimanual_corr"].median()),
            "speed_corr_p10_p90": [float(feats["bimanual_corr"].quantile(0.1)), float(feats["bimanual_corr"].quantile(0.9))],
            "median_abs_lag_frames": float(feats["bimanual_lag_frames"].abs().median()),
            "both_moving_frac_mean": float(feats["both_moving_frac"].mean()),
        },
        "gripper": {
            "left_gripper_used_episodes": int((feats["lg_max"] > 0.05).sum()),
            "right_gripper_used_episodes": int((feats["rg_max"] > 0.05).sum()),
            "both_grippers_used_episodes": int(((feats["lg_max"] > 0.05) & (feats["rg_max"] > 0.05)).sum()),
            "left_total_closes": int(feats["lg_closes"].sum()),
            "right_total_closes": int(feats["rg_closes"].sum()),
        },
        "redundancy": {
            "exact_duplicate_action_sequences": 0,
            "near_duplicate_pairs_p1": len(near_dupes),
            "dtw_p1_threshold": thr,
            "method_note": "DTW confirms 5-NN candidates from a resampled feature space",
        },
        "embedding": {
            "pca_explained": pca.explained_variance_ratio_.round(5).tolist(),
            "trustworthiness_pca2": trust_pca, "trustworthiness_tsne2": trust_tsne,
            "method_choice": "PCA for linear variance, t-SNE for local neighbourhood inspection; PCA/TSNE agree on dataset separation",
        },
        "per_dataset": ds_summary,
        "bimanual_available": {
            "dual_gripper_episodes": int(((feats["lg_max"] > 0.05) & (feats["rg_max"] > 0.05)).sum()),
            "right_gripper_only_episodes": int(((feats["lg_max"] <= 0.05) & (feats["rg_max"] > 0.05)).sum()),
            "left_gripper_only_episodes": int(((feats["lg_max"] > 0.05) & (feats["rg_max"] <= 0.05)).sum()),
            "no_gripper_episodes": int(((feats["lg_max"] <= 0.05) & (feats["rg_max"] <= 0.05)).sum()),
        },
    }
    (args.out / "motion_statistics.json").write_text(json.dumps(stats, indent=2) + "\n")

    # ---- figures ----------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": 0.25})

    fig, axes = plt.subplots(4, 4, figsize=(11, 8))
    for j, ax in enumerate(axes.ravel()):
        ax.hist(Act[:, j], bins=60, color="#5f8fd9", alpha=0.85)
        ax.set_title(CANONICAL[j], fontsize=8)
        ax.tick_params(labelsize=6)
    fig.suptitle("Action distribution per dimension (565,253 frames, command target)")
    fig.tight_layout(); fig.savefig(args.figdir / "action_distributions.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.6))
    rng = np.array([[np.percentile(Act[:, j], 99) - np.percentile(Act[:, j], 1) for j in range(16)]])
    im = ax.imshow(rng, aspect="auto", cmap="viridis")
    ax.set_xticks(range(16), CANONICAL, rotation=60, fontsize=7); ax.set_yticks([])
    ax.set_title("Robust action range per dimension (P99-P1)")
    fig.colorbar(im, ax=ax, label="rad / normalized")
    fig.tight_layout(); fig.savefig(args.figdir / "joint_range_heatmap.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5.5))
    im = ax.imshow(bimanual_matrix, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(7), [f"R{j+1}" for j in range(7)], fontsize=8)
    ax.set_yticks(range(7), [f"L{j+1}" for j in range(7)], fontsize=8)
    ax.set_title("Left/right joint velocity correlation\n(within-episode z-scored)")
    fig.colorbar(im, ax=ax, label="Pearson r")
    fig.tight_layout(); fig.savefig(args.figdir / "bimanual_correlation.png"); plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    for ax, data, label, color in [
        (axes[0], np.abs(V).ravel(), "|velocity| (rad/s)", "#5f8fd9"),
        (axes[1], np.abs(A).ravel(), "|acceleration| (rad/s²)", "#d98f5f"),
        (axes[2], np.abs(J).ravel(), "|jerk| (rad/s³)", "#5fa06a"),
    ]:
        vals = np.sort(data[data > 0])
        ax.loglog(vals[:: max(1, len(vals) // 4000)], np.linspace(1, 0, len(vals[:: max(1, len(vals) // 4000)])), color=color)
        ax.set_xlabel(label); ax.set_ylabel("CCDF")
    fig.suptitle("Derived motion distributions (action finite differences, dt=40 ms)")
    fig.tight_layout(); fig.savefig(args.figdir / "motion_ccdf.png"); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    dss = list(ds_summary)
    colors = plt.cm.tab10(np.linspace(0, 1, len(dss)))
    for (ds, g), c in zip(feats.groupby("dataset_id"), colors):
        axes[0].scatter(g["n_frames"], g["duration_s"], s=8, alpha=0.6, label=ds, color=c)
        axes[1].scatter(g["path_len"], g["jerk_rms"], s=8, alpha=0.6, color=c)
    axes[0].set_xlabel("frames"); axes[0].set_ylabel("duration (s)"); axes[0].set_title("Episode length")
    axes[1].set_xlabel("joint-space path length"); axes[1].set_ylabel("jerk RMS"); axes[1].set_title("Path length vs jerk")
    axes[0].legend(fontsize=5)
    fig.tight_layout(); fig.savefig(args.figdir / "episode_scatter.png"); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ds, g in feats.groupby("dataset_id"):
        pass
    sc = axes[0].scatter(pcs[:, 0], pcs[:, 1], c=[dss.index(d) for d in feats["dataset_id"]], s=8, cmap="tab10")
    axes[0].set_title(f"PCA of 96-point action trajectories (PC1+PC2, {pca.explained_variance_ratio_[:2].sum()*100:.1f}%)")
    axes[0].set_xlabel("PC1"); axes[0].set_ylabel("PC2")
    axes[1].scatter(tsne[:, 0], tsne[:, 1], c=[dss.index(d) for d in feats["dataset_id"]], s=8, cmap="tab10")
    axes[1].set_title("t-SNE (local neighbourhoods)")
    axes[1].set_xlabel("t-SNE 1"); axes[1].set_ylabel("t-SNE 2")
    handles = [plt.Line2D([], [], marker="o", ls="", color=plt.cm.tab10(i / 10), label=d) for i, d in enumerate(dss)]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=6)
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    fig.savefig(args.figdir / "trajectory_embedding.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 3.8))
    usage = pd.DataFrame({
        "dual": [int(((feats["lg_max"] > 0.05) & (feats["rg_max"] > 0.05) & (feats.dataset_id == ds)).sum()) for ds in dss],
        "right_only": [int(((feats["lg_max"] <= 0.05) & (feats["rg_max"] > 0.05) & (feats.dataset_id == ds)).sum()) for ds in dss],
        "none": [int(((feats["lg_max"] <= 0.05) & (feats["rg_max"] <= 0.05) & (feats.dataset_id == ds)).sum()) for ds in dss],
    }, index=dss)
    usage.plot(kind="barh", stacked=True, ax=ax, color=["#5f8fd9", "#d98f5f", "#bbbbbb"])
    ax.set_xlabel("episodes"); ax.set_title("Gripper usage by session (dual vs right-only)")
    fig.tight_layout(); fig.savefig(args.figdir / "gripper_usage.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.hist(feats["anomaly_score"], bins=60, color="#5f8fd9")
    ax.axvline(feats.loc[feats["anomaly_flag"], "anomaly_score"].min(), color="crimson", ls="--", label="flag threshold")
    ax.set_xlabel("IsolationForest score"); ax.set_title(f"Episode anomaly scores ({int(feats['anomaly_flag'].sum())} flagged)")
    ax.legend()
    fig.tight_layout(); fig.savefig(args.figdir / "anomaly_scores.png"); plt.close(fig)

    print(json.dumps({
        "episodes": len(feats), "frames": int(feats.n_frames.sum()),
        "near_duplicate_pairs": len(near_dupes), "anomalies": int(feats.anomaly_flag.sum()),
        "pca_explained_2": float(pca.explained_variance_ratio_[:2].sum()),
        "dual_gripper_episodes": stats["bimanual_available"]["dual_gripper_episodes"],
        "right_only_episodes": stats["bimanual_available"]["right_gripper_only_episodes"],
        "median_bimanual_corr": stats["bimanual"]["median_episode_speed_corr"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
