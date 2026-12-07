#!/usr/bin/env python3
"""Phase 2: automatic motion-primitive discovery in the JCR_MMR_002 corpus.

Segments every episode with PELT change points plus gripper event boundaries,
clusters the segments, and writes a candidate (never production) skill library.

All primitives are candidate motion segments derived from the teleop command
target. Names stay neutral (MP-xxx); semantic tags are evidence-labelled and
never claim task success.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import ruptures as rpt
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import trustworthiness
from umap import UMAP
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

CANONICAL = [
    "left_joint1", "left_joint2", "left_joint3", "left_joint4",
    "left_joint5", "left_joint6", "left_joint7", "left_gripper",
    "right_joint1", "right_joint2", "right_joint3", "right_joint4",
    "right_joint5", "right_joint6", "right_joint7", "right_gripper",
]
PEN = 15.0
MIN_SEG = 10  # 0.4 s at 25 Hz


def resample(x: np.ndarray, n: int) -> np.ndarray:
    if len(x) == n:
        return x.copy()
    t0 = np.linspace(0, 1, len(x)); t1 = np.linspace(0, 1, n)
    return np.stack([np.interp(t1, t0, x[:, d]) for d in range(x.shape[1])], axis=1)


def gripper_breakpoints(a: np.ndarray) -> list[int]:
    bps = []
    for g in (7, 15):
        d = np.abs(np.diff(a[:, g]))
        bps.extend((np.where(d > 0.05)[0] + 1).tolist())
    return bps


def segment_episode(a: np.ndarray, state: np.ndarray, t_ms: np.ndarray) -> list[tuple[int, int]]:
    algo = rpt.Pelt(model="l2", min_size=MIN_SEG, jump=5).fit(a)
    bps = sorted(set(algo.predict(pen=PEN) + gripper_breakpoints(a)))
    bounds = [0] + [b for b in bps if 0 < b < len(a)] + [len(a)]
    # merge segments shorter than MIN_SEG into the previous one
    merged = [bounds[0]]
    for b in bounds[1:]:
        if b - merged[-1] < MIN_SEG and b != bounds[-1]:
            continue
        merged.append(b)
    if merged[-1] != len(a):
        merged.append(len(a))
    return list(zip(merged[:-1], merged[1:]))


def segment_features(a: np.ndarray, s: np.ndarray, i0: int, i1: int, dt: float,
                     global_std: np.ndarray, ds: str, ep: str, task: str) -> tuple[dict, np.ndarray]:
    seg = a[i0:i1].astype(np.float64)
    v = np.diff(seg, axis=0) / dt if len(seg) > 1 else np.zeros((1, 16))
    d = seg[-1] - seg[0]
    path = float(np.abs(np.diff(seg, axis=0)).sum()) if len(seg) > 1 else 0.0
    vl = np.linalg.norm(v[:, :7], axis=1); vr = np.linalg.norm(v[:, 8:15], axis=1)
    lg_d = float(seg[-1, 7] - seg[0, 7]); rg_d = float(seg[-1, 15] - seg[0, 15])
    disp_l = float(np.linalg.norm(d[:7])); disp_r = float(np.linalg.norm(d[8:15]))
    # direction consistency of the resampled path
    rs = resample(seg, 16)
    steps = np.diff(rs, axis=0)
    steps = steps / (np.linalg.norm(steps, axis=1, keepdims=True) + 1e-9)
    dir_consistency = float(np.linalg.norm(steps.mean(axis=0)))
    feat = {
        "dataset_id": ds, "episode_id": ep, "task": task,
        "i0": int(i0), "i1": int(i1), "n_frames": int(i1 - i0),
        "t0_s": float(i0 * dt), "t1_s": float(i1 * dt), "duration_s": float((i1 - i0) * dt),
        "path_len": path, "disp_l": disp_l, "disp_r": disp_r,
        "disp_l_norm": disp_l / (path + 1e-9), "disp_r_norm": disp_r / (path + 1e-9),
        "mean_speed": float(np.linalg.norm(v, axis=1).mean()),
        "max_speed": float(np.linalg.norm(v, axis=1).max()),
        "left_motion_frac": float((vl > 0.05).mean()), "right_motion_frac": float((vr > 0.05).mean()),
        "lg_delta": lg_d, "rg_delta": rg_d,
        "both_moving_frac": float(((vl > 0.05) & (vr > 0.05)).mean()),
        "dir_consistency": dir_consistency,
        "jerk_rms": float(np.sqrt(np.mean((np.diff(v, axis=0) / dt) ** 2))) if len(v) > 2 else 0.0,
        "reversals": int((np.abs(np.diff(np.sign(v), axis=0)) > 0).sum()),
    }
    # shape: delta from segment start, normalised by global action std
    shape = (resample(seg, 32) - seg[0]) / (global_std + 1e-9)
    return feat, shape.ravel()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--figdir", required=True, type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.figdir.mkdir(parents=True, exist_ok=True)

    idx = pd.read_parquet(args.cache / "episode_index.parquet")
    # global per-dim std for shape normalisation
    sample = [np.load(args.cache / "episodes" / r.dataset_id / f"{r.episode_id}.npz")["action"]
              for r in idx.itertuples()]
    allact = np.concatenate(sample)
    global_std = allact.std(axis=0)

    rows, shapes, rep_actions = [], [], []
    ep_segments: dict[tuple[str, str], list[int]] = defaultdict(list)
    for r in idx.itertuples():
        z = np.load(args.cache / "episodes" / r.dataset_id / f"{r.episode_id}.npz")
        a = z["action"].astype(np.float64); s = z["state"].astype(np.float64)
        dt = float(np.median(np.diff(z["source_ms"]))) / 1000.0 or 0.04
        segs = segment_episode(a, s, z["source_ms"])
        for i0, i1 in segs:
            f, sh = segment_features(a, s, i0, i1, dt, global_std, r.dataset_id, r.episode_id, r.task)
            f["seg_index"] = len(rows)
            f["source_ms0"] = float(z["source_ms"][i0])
            rows.append(f); shapes.append(sh)
            ep_segments[(r.dataset_id, r.episode_id)].append(len(rows) - 1)
            rep_actions.append(a[i0:i1])

    seg = pd.DataFrame(rows)
    Xshape = np.stack(shapes)
    scalar_cols = ["duration_s", "path_len", "disp_l", "disp_r", "mean_speed", "max_speed",
                   "left_motion_frac", "right_motion_frac", "lg_delta", "rg_delta",
                   "both_moving_frac", "dir_consistency", "jerk_rms", "reversals"]
    sc = StandardScaler().fit(seg[scalar_cols].to_numpy(dtype=float))
    X = np.concatenate([Xshape, sc.transform(seg[scalar_cols].to_numpy(dtype=float)) * 0.6], axis=1)
    Xz = StandardScaler().fit_transform(X)
    pca = PCA(n_components=min(32, Xz.shape[1]), whiten=True, random_state=0).fit(Xz)
    Z = pca.transform(Xz)

    # --- clustering comparison -------------------------------------------
    rng = np.random.default_rng(0)
    sub = rng.choice(len(Z), size=min(5000, len(Z)), replace=False)
    best = None
    k_candidates = list(range(6, 26, 2))
    for k in k_candidates:
        km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(Z)
        sil = silhouette_score(Z[sub], km.labels_[sub])
        if best is None or sil > best[1]:
            best = (k, sil, km)
    k_best, sil_best, km = best
    hdb = HDBSCAN(min_cluster_size=80, min_samples=20, cluster_selection_epsilon=0.0).fit(Z)
    hdb_labels = hdb.labels_
    hdb_clusters = len(set(hdb_labels)) - (1 if -1 in hdb_labels else 0)
    hdb_noise = float((hdb_labels == -1).mean())
    hdb_sil = float(silhouette_score(Z[sub], hdb_labels[sub])) if hdb_clusters > 1 else -1.0
    use_hdb = hdb_clusters >= 5 and hdb_noise < 0.30 and hdb_sil > sil_best
    labels = hdb_labels if use_hdb else km.labels_
    method = "HDBSCAN" if use_hdb else f"KMeans(k={k_best})"

    # stability: 10 KMeans restarts, ARI against the chosen KMeans labels
    if not use_hdb:
        aris = []
        for seed in range(10):
            km2 = KMeans(n_clusters=k_best, n_init=10, random_state=seed + 1).fit(Z)
            aris.append(adjusted_rand_score(labels, km2.labels_))
        stability = {"metric": "ARI across 10 KMeans restarts", "mean": float(np.mean(aris)), "min": float(np.min(aris))}
    else:
        # bootstrap stability on 80% subsamples, ARI of cluster assignment via nearest centroid
        aris = []
        cents = np.stack([Z[labels == c].mean(axis=0) for c in sorted(set(labels)) if c != -1])
        base = np.argmin(((Z[:, None, :] - cents[None]) ** 2).sum(-1), axis=1)
        for seed in range(10):
            mask = rng.random(len(Z)) < 0.8
            km2 = KMeans(n_clusters=cents.shape[0], n_init=10, random_state=seed).fit(Z[mask])
            pred = km2.predict(Z)
            aris.append(adjusted_rand_score(base[mask], pred[mask]))
        stability = {"metric": "ARI of 10 80% bootstrap fits", "mean": float(np.mean(aris)), "min": float(np.min(aris))}

    seg["cluster"] = labels
    # assign MP ids by size, only non-noise clusters
    counts = Counter(labels)
    order = [c for c, _ in counts.most_common() if c != -1]
    mp_map = {c: f"MP-{i+1:03d}" for i, c in enumerate(order)}
    seg["skill_id"] = [mp_map.get(c, "MP-NOISE") for c in labels]

    # --- descriptors + library -------------------------------------------
    library = []
    for c in order:
        g = seg[seg["cluster"] == c]
        if len(g) < 5:
            continue
        mp = mp_map[c]
        arm = "right" if g["right_motion_frac"].mean() > g["left_motion_frac"].mean() + 0.05 else (
            "left" if g["left_motion_frac"].mean() > g["right_motion_frac"].mean() + 0.05 else "both")
        gripper = "close" if (g["rg_delta"].mean() + g["lg_delta"].mean()) < -0.1 else (
            "open" if (g["rg_delta"].mean() + g["lg_delta"].mean()) > 0.1 else "static")
        # semantic tag only with direct evidence; otherwise neutral
        semantic = None
        if gripper == "close" and g["path_len"].median() < 1.0:
            semantic = "grasp-like (gripper closes with little arm travel)"
        elif gripper == "open" and g["path_len"].median() < 1.0:
            semantic = "release-like (gripper opens with little arm travel)"
        elif gripper == "static" and g["path_len"].median() >= 1.0:
            semantic = "free-space transport-like (no gripper event, sustained travel)"
        medoid_idx = int(g.index[(np.abs(Z[g.index] - Z[g.index].mean(axis=0)).sum(axis=1)).argmin()])
        sources = g.apply(lambda r: f"{r.dataset_id}/{r.episode_id}@{r.t0_s:.2f}-{r.t1_s:.2f}", axis=1).tolist()
        # transition successors
        succ = Counter()
        for (ds, ep), ids in ep_segments.items():
            for a_i, b_i in zip(ids, ids[1:]):
                if seg.loc[a_i, "cluster"] == c and seg.loc[b_i, "cluster"] != c:
                    succ[mp_map.get(seg.loc[b_i, "cluster"], "NOISE")] += 1
        library.append({
            "skill_id": mp, "status": "candidate",
            "cluster_method": method,
            "instances": int(len(g)),
            "frequency": round(float(len(g) / len(seg)), 4),
            "mean_duration_s": round(float(g["duration_s"].mean()), 3),
            "median_duration_s": round(float(g["duration_s"].median()), 3),
            "mean_path_len": round(float(g["path_len"].mean()), 4),
            "mean_speed": round(float(g["mean_speed"].mean()), 4),
            "direction_consistency": round(float(g["dir_consistency"].mean()), 4),
            "dominant_arm": arm,
            "gripper_event": gripper,
            "semantic_tag": semantic,
            "semantic_confidence": "low" if semantic else "none",
            "bimanual_fraction": round(float(g["both_moving_frac"].mean()), 4),
            "action_dims_used": 16,
            "source_datasets": g["dataset_id"].value_counts().to_dict(),
            "representative_segment": f"{seg.loc[medoid_idx, 'dataset_id']}/{seg.loc[medoid_idx, 'episode_id']}@{seg.loc[medoid_idx, 't0_s']:.2f}-{seg.loc[medoid_idx, 't1_s']:.2f}",
            "sources_sample": sources[:12],
            "top_successors": succ.most_common(5),
            "stability": stability,
            "applicable_devices": ["jcr-mmr-002 (JCR_MMR_002 dual AR5, 7-DoF per arm)"],
            "known_limits": [
                "derived from teleop command targets, not measured joint motion",
                "joint-space only; no task-frame or object semantics",
                "candidate primitive, not a registered production skill",
            ],
        })
        seg.loc[g.index, "skill_id"] = mp

    seg.to_parquet(args.out / "segments.parquet", index=False)
    np.savez_compressed(args.out / "segment_shapes.npz", shapes=Xshape, z=Z,
                        labels=labels, **{"pca_components": pca.components_})

    # transition matrix
    mp_ids = [mp_map[c] for c in order]
    mat = pd.DataFrame(0, index=mp_ids + ["MP-NOISE"], columns=mp_ids + ["MP-NOISE"], dtype=float)
    for ids in ep_segments.values():
        for a_i, b_i in zip(ids, ids[1:]):
            mat.loc[seg.loc[a_i, "skill_id"], seg.loc[b_i, "skill_id"]] += 1
    row_sums = mat.sum(axis=1).replace(0, np.nan)
    trans = (mat.div(row_sums, axis=0)).fillna(0)
    trans.to_csv(args.out / "primitive_transition_matrix.csv")

    # UMAP for visualisation
    umap_xy = UMAP(n_neighbors=25, min_dist=0.1, random_state=0, n_jobs=1).fit_transform(Z[sub][:, :16])
    trust_pca = float(trustworthiness(Z[sub][:, :16], Z[sub][:, :2], n_neighbors=10))
    trust_umap = float(trustworthiness(Z[sub][:, :16], umap_xy, n_neighbors=10))
    np.savez_compressed(args.out / "skill_embeddings.npz", umap=umap_xy, sample_idx=sub,
                        labels=labels[sub], pca=Z[sub][:, :2])

    # representative trajectories for animation
    reps = {}
    for item in library:
        mp = item["skill_id"]; med = item["representative_segment"]
        ds_ep, rng_s = med.split("@"); ds, ep = ds_ep.split("/")
        t0, t1 = [float(x) for x in rng_s.split("-")]
        i0, i1 = int(round(t0 * 25)), int(round(t1 * 25))
        z = np.load(args.cache / "episodes" / ds / f"{ep}.npz")
        reps[mp] = z["action"][i0:i1]
    np.savez_compressed(args.out / "representative_trajectories.npz", **reps)

    method_report = {
        "segmentation": {
            "chosen": "PELT l2, pen=15, min_size=10 (0.4 s) + gripper-event boundaries",
            "alternatives_considered": ["PELT rbf", "fixed windows", "rest-threshold segmentation"],
            "why": "teleop rarely pauses (rest frames 9% median), so rest-only segmentation under-segments; PELT l2 finds direction changes and gripper events anchor semantic boundaries",
            "penalty_calibration": {"5": 13.0, "10": 10.5, "20": 7.5, "40": 6.0, "80": 5.0},
        },
        "clustering": {
            "chosen": method,
            "kmeans_best_k": k_best, "kmeans_silhouette": round(float(sil_best), 4),
            "hdbscan_clusters": hdb_clusters, "hdbscan_noise_fraction": round(hdb_noise, 4),
            "hdbscan_silhouette": round(hdb_sil, 4),
            "stability": stability,
        },
        "embedding": {"pca_trustworthiness": trust_pca, "umap_trustworthiness": trust_umap,
                      "note": "UMAP on PCA-32 segment features; trustworthiness on 10-NN"},
        "counts": {"segments": int(len(seg)), "clusters": len(order), "noise": int((seg["skill_id"] == "MP-NOISE").sum())},
    }
    (args.out / "method_selection.json").write_text(json.dumps(method_report, indent=2) + "\n")
    (args.out / "motion_primitive_library.json").write_text(json.dumps({
        "schema": "jcheng.hxm.motion-primitive-library.v1",
        "status": "candidate-only; not registered as executable skills",
        "truth": "derived from teleop command targets; no measured-joint claim",
        "method": method_report,
        "primitives": library,
    }, indent=2) + "\n")

    # --- figures -----------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": 0.25})

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.hist(seg["duration_s"], bins=60, color="#5f8fd9")
    ax.set_xlabel("segment duration (s)"); ax.set_ylabel("segments")
    ax.set_title(f"{len(seg)} candidate primitives, median {seg['duration_s'].median():.2f} s")
    fig.tight_layout(); fig.savefig(args.figdir / "segment_durations.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 7))
    cmap = plt.cm.tab20
    for i, c in enumerate(order):
        m = labels[sub] == c
        ax.scatter(umap_xy[m, 0], umap_xy[m, 1], s=6, color=cmap(i % 20), label=mp_map[c])
    ax.set_title(f"Primitive embedding ({method}); {len(order)} clusters")
    ax.legend(fontsize=6, ncol=2, markerscale=2)
    fig.tight_layout(); fig.savefig(args.figdir / "primitive_clusters.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(trans.to_numpy(), cmap="magma", vmin=0)
    ax.set_xticks(range(len(trans)), trans.columns, rotation=60, fontsize=7)
    ax.set_yticks(range(len(trans)), trans.index, fontsize=7)
    ax.set_xlabel("next primitive"); ax.set_ylabel("current primitive")
    ax.set_title("Primitive transition probability (within episode)")
    fig.colorbar(im, ax=ax)
    fig.tight_layout(); fig.savefig(args.figdir / "primitive_transitions.png"); plt.close(fig)

    # representative trajectories grid (joint curves)
    n_show = min(8, len(reps))
    fig, axes = plt.subplots(n_show, 1, figsize=(9, 1.65 * n_show), sharex=True)
    if n_show == 1:
        axes = [axes]
    for ax, (mp, arr) in zip(axes, list(reps.items())[:n_show]):
        t = np.arange(len(arr)) / 25.0
        ax.plot(t, arr[:, :7], lw=0.8, alpha=0.8)
        ax.plot(t, arr[:, 8:15], lw=0.8, ls="--", alpha=0.8)
        ax.plot(t, arr[:, 7], lw=1.2, color="k"); ax.plot(t, arr[:, 15], lw=1.2, color="r")
        ax.set_ylabel(mp, rotation=0, labelpad=22, fontsize=8)
    axes[-1].set_xlabel("time (s); solid=left arm, dashed=right arm, black/red=grippers")
    fig.suptitle("Representative candidate primitive trajectories (joint space)")
    fig.tight_layout(); fig.savefig(args.figdir / "representative_trajectories.png"); plt.close(fig)

    # GIF animations for the first 6 clusters
    from matplotlib.animation import FuncAnimation, PillowWriter
    for mp, arr in list(reps.items())[:6]:
        fig, ax = plt.subplots(figsize=(6, 3.2))
        lines = [ax.plot([], [], lw=1)[0] for _ in range(16)]
        ax.set_xlim(0, len(arr) / 25.0); ax.set_ylim(arr.min() - 0.2, arr.max() + 0.2)
        ax.set_xlabel("time (s)"); ax.set_ylabel("command (rad / norm)")
        ax.set_title(f"{mp} representative trajectory")

        def update(i, arr=arr, lines=lines):
            for j, ln in enumerate(lines):
                ln.set_data(np.arange(i + 1) / 25.0, arr[: i + 1, j])
            return lines

        anim = FuncAnimation(fig, update, frames=range(1, len(arr), 3), interval=40, blit=True)
        anim.save(args.figdir / f"{mp}_animation.gif", writer=PillowWriter(fps=25))
        plt.close(fig)

    print(json.dumps({
        "segments": len(seg), "clusters": len(order), "method": method,
        "stability": stability, "noise_frac": round(float((seg['skill_id'] == 'MP-NOISE').mean()), 4),
        "median_duration": round(float(seg['duration_s'].median()), 3),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
