#!/usr/bin/env python3
"""Phase 3 evaluation: multi-horizon, autoregressive rollout, latency, leaderboard."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase3_learning import (  # noqa: E402
    EXTRA, TEST, TRAIN, VAL, CondDiffusion, EpisodeStore, build_model,
)

CANONICAL = [
    "left_joint1", "left_joint2", "left_joint3", "left_joint4",
    "left_joint5", "left_joint6", "left_joint7", "left_gripper",
    "right_joint1", "right_joint2", "right_joint3", "right_joint4",
    "right_joint5", "right_joint6", "right_joint7", "right_gripper",
]


def metrics(pred, true, prev, vel_p99, acc_p99):
    mae = np.abs(pred - true)
    d = np.abs(pred[:, 0] - prev)
    acc = np.abs(np.diff(pred, axis=1)) if pred.shape[1] > 1 else np.zeros((len(pred), 1, 16))
    return {
        "mae": float(mae.mean()),
        "mae_by_horizon": mae.mean(axis=(0, 2)).round(5).tolist(),
        "left_mae": float(mae[:, :, :7].mean()),
        "right_mae": float(mae[:, :, 8:15].mean()),
        "gripper_mae": float(mae[:, :, [7, 15]].mean()),
        "continuity_delta": float(d.mean()),
        "vel_p99_violation_frac": float((d > vel_p99[None, :] * 1.25).mean()),
        "acc_p99_violation_frac": float((acc > acc_p99[None, None, :] * 1.25).mean()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True, type=Path)
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--figdir", required=True, type=Path)
    ap.add_argument("--profile", required=True, type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.figdir.mkdir(parents=True, exist_ok=True)
    prof = yaml.safe_load(args.profile.read_text())
    lower = np.array([j["lower"] for j in prof["joints"]]); upper = np.array([j["upper"] for j in prof["joints"]])

    runs = [json.loads(l) for l in open(args.run / "runs.jsonl")]
    best = min(runs, key=lambda r: r["test"]["mae"])
    print("best one-step run:", best["run_id"], best["test"]["mae"])

    H = 10
    te = EpisodeStore(args.cache, TEST, stride=1, chunk=8, history=H)
    tr = EpisodeStore(args.cache, TRAIN, stride=2, chunk=1, history=H)
    A = np.concatenate(tr.actions)
    mean = A.mean(axis=0); std = A.std(axis=0) + 1e-6
    v = np.diff(A, axis=0) / 0.04
    vel_p99 = np.percentile(np.abs(v), 99, axis=0)
    acc_p99 = np.percentile(np.abs(np.diff(v, axis=0) / 0.04), 99, axis=0)

    # ---- baselines at chunk 8 -------------------------------------------
    def baseline(name, store, limit=None):
        n = len(store) if limit is None else min(limit, len(store))
        P, T, V = [], [], []
        for i0 in range(0, n, 2048):
            idxs = list(range(i0, min(n, i0 + 2048)))
            x, y = store.batch(idxs)
            prev = x[:, -1]
            if name == "zoh":
                p = np.repeat(prev[:, None], y.shape[1], axis=1)
            elif name == "cv":
                dv = x[:, -1] - x[:, -2]
                p = np.stack([prev + dv * (k + 1) for k in range(y.shape[1])], axis=1)
            elif name == "mean":
                p = np.repeat(mean[None, None].repeat(len(idxs), 0), y.shape[1], axis=1)
            p = np.clip(p, lower, upper)
            P.append(p); T.append(y); V.append(prev)
        return metrics(np.concatenate(P), np.concatenate(T), np.concatenate(V), vel_p99, acc_p99)

    base_metrics = {n: baseline(n, te, 40000) for n in ["zoh", "cv", "mean"]}

    # ---- load each neural run and evaluate test/extra -------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    loaded = {}
    for r in runs:
        cfg = r["config"]; chunk = cfg["chunk"]
        name = r["model"]
        if name == "diffusion":
            model = CondDiffusion(H * 16, chunk * 16, hidden=cfg.get("hidden", 512),
                                  steps=cfg.get("diffusion_steps", 50)).to(device)
        elif name == "mlp":
            model = build_model(name, 16 * H, chunk * 16, cfg).to(device)
        else:
            model = build_model(name, 16, chunk * 16, cfg).to(device)
        ck = torch.load(r["checkpoint"], map_location=device)
        model.load_state_dict(ck["state"]); model.eval()
        loaded[name + f"-c{chunk}"] = (model, chunk)
        params = sum(p.numel() for p in model.parameters())
        size_mb = Path(r["checkpoint"]).stat().st_size / 1e6
        rows.append({"run_id": r["run_id"], "model": name, "chunk": chunk,
                     "params": params, "checkpoint_mb": round(size_mb, 2),
                     "val_mse": r["best_val_mse"], **{f"test_{k}": v for k, v in r["test"].items()}})

    # extra held-out sessions for every neural run
    for ds in EXTRA:
        ex = EpisodeStore(args.cache, [ds], stride=3, chunk=8, history=H)
        for key, (model, chunk) in loaded.items():
            ex.chunk = chunk; ex.rebuild_index()
            n = min(len(ex), 20000)
            P, T, V = [], [], []
            with torch.no_grad():
                for i0 in range(0, n, 1024):
                    idxs = list(range(i0, min(n, i0 + 1024)))
                    x, y = ex.batch(idxs)
                    xt = torch.from_numpy((x - mean) / std).float().to(device)
                    p = model.sample(xt.flatten(1)) if isinstance(model, CondDiffusion) else model(xt)
                    p = p.view(len(idxs), chunk, 16).cpu().numpy() * std + mean
                    P.append(p); T.append(y); V.append(x[:, -1])
            m = metrics(np.concatenate(P), np.concatenate(T), np.concatenate(V), vel_p99, acc_p99)
            for row in rows:
                if row["model"] + f"-c{row['chunk']}" == key:
                    row[f"extra_{ds}_mae"] = m["mae"]
                    row[f"extra_{ds}_mae_h8"] = m["mae_by_horizon"][-1]

    # ---- autoregressive rollout ----------------------------------------
    def rollout(model, chunk, store, episodes, starts=5, steps=100, baseline=None):
        errs = []; conts = []; corr_err = []
        for ep in episodes:
            a = store.actions[ep]
            if len(a) < H + steps + 1:
                continue
            for start in np.linspace(H, len(a) - steps - 1, starts).astype(int):
                ctx = a[start - H:start].copy()
                pred = []
                for k in range(steps):
                    if baseline == "zoh":
                        nxt = ctx[-1]
                    elif baseline == "cv":
                        nxt = ctx[-1] + (ctx[-1] - ctx[-2])
                        nxt = np.clip(nxt, lower, upper)
                    else:
                        xt = torch.from_numpy(((ctx[None] - mean) / std)).float().to(device)
                        with torch.no_grad():
                            p = model.sample(xt.flatten(1)) if isinstance(model, CondDiffusion) else model(xt)
                        nxt = p.view(1, chunk, 16)[0, 0].cpu().numpy() * std + mean
                    pred.append(nxt)
                    ctx = np.vstack([ctx[1:], nxt])
                pred = np.array(pred)
                true = a[start:start + steps]
                errs.append(np.abs(pred - true))
                conts.append(float(np.abs(np.diff(pred, axis=0)).mean()))
                sl = np.linalg.norm(np.diff(pred[:, :7], axis=0), axis=1)
                sr = np.linalg.norm(np.diff(pred[:, 8:15], axis=0), axis=1)
                tl = np.linalg.norm(np.diff(true[:, :7], axis=0), axis=1)
                trr = np.linalg.norm(np.diff(true[:, 8:15], axis=0), axis=1)
                cp = np.corrcoef(sl, sr)[0, 1] if sl.std() > 1e-9 and sr.std() > 1e-9 else 0
                ct = np.corrcoef(tl, trr)[0, 1] if tl.std() > 1e-9 and trr.std() > 1e-9 else 0
                corr_err.append(abs(cp - ct))
        e = np.stack(errs)
        return {"mae_by_horizon": e.mean(axis=(0, 2)).round(5).tolist(),
                "mae_h1": float(e[:, 0].mean()), "mae_h10": float(e[:, 9].mean()),
                "mae_h25": float(e[:, 24].mean()), "mae_h50": float(e[:, 49].mean()),
                "mae_h100": float(e[:, 99].mean()),
                "continuity": float(np.mean(conts)),
                "bimanual_corr_error": float(np.mean(corr_err))}

    # pick the best long-horizon neural run (h8 error), not only one-step
    best_long = min([r for r in runs if r["config"]["chunk"] >= 8], key=lambda r: r["test"]["mae_by_horizon"][-1])
    key = best_long["model"] + f"-c{best_long['config']['chunk']}"
    model, chunk = loaded[key]
    te_small = EpisodeStore(args.cache, TEST, stride=1, chunk=1, history=H)
    eps = list(range(min(30, len(te_small.actions))))
    roll = {"baseline_zoh": rollout(None, 1, te_small, eps, baseline="zoh"),
            "baseline_cv": rollout(None, 1, te_small, eps, baseline="cv"),
            key: rollout(model, chunk, te_small, eps)}
    print("rollout done", {k: (v["mae_h10"], v["mae_h100"]) for k, v in roll.items()})

    # ---- latency / resources -------------------------------------------
    lat = {}
    for key, (model, chunk) in loaded.items():
        model.eval()
        x = np.zeros((1, H, 16), dtype=np.float32)
        def fwd(b):
            return model.sample(b.flatten(1)) if isinstance(model, CondDiffusion) else model(b)
        with torch.no_grad():
            for _ in range(3):
                _ = fwd(torch.from_numpy(x).to(device))
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(30):
                _ = fwd(torch.from_numpy(x).to(device))
            torch.cuda.synchronize()
            ms1 = (time.perf_counter() - t0) * 1000 / 30
            xb = torch.zeros((64, H, 16), dtype=torch.float32, device=device)
            for _ in range(2):
                _ = fwd(xb)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(10):
                _ = fwd(xb)
            torch.cuda.synchronize()
            ms64 = (time.perf_counter() - t0) * 1000 / 10
        lat[key] = {"latency_ms_b1": round(ms1, 3), "latency_ms_b64": round(ms64, 3),
                    "gpu_mem_mb": round(torch.cuda.max_memory_allocated() / 1e6, 1),
                    "params": sum(p.numel() for p in model.parameters())}

    # ---- leaderboard ----------------------------------------------------
    board = []
    for k, m in base_metrics.items():
        board.append({"rank": 0, "run_id": f"baseline-{k}", "model": k, "chunk": 8,
                      "params": 0, "mae_h1": m["mae_by_horizon"][0], "mae_h8": m["mae_by_horizon"][-1],
                      "moving_mae": None, "left_mae": m["left_mae"], "right_mae": m["right_mae"],
                      "gripper_mae": m["gripper_mae"], "continuity": m["continuity_delta"],
                      "vel_violation": m["vel_p99_violation_frac"], "size_mb": 0.0})
    for r in rows:
        board.append({"rank": 0, "run_id": r["run_id"], "model": r["model"], "chunk": r["chunk"],
                      "params": r["params"],
                      "mae_h1": r["test_mae_by_horizon"][0],
                      "mae_h8": r["test_mae_by_horizon"][-1],
                      "moving_mae": r.get("test_mae_moving"),
                      "left_mae": r["test_left_mae"], "right_mae": r["test_right_mae"],
                      "gripper_mae": r["test_gripper_mae"],
                      "continuity": r["test_continuity_delta"],
                      "vel_violation": r["test_vel_p99_violation_frac"],
                      "size_mb": r["checkpoint_mb"]})
    board = sorted(board, key=lambda x: (0 if x["chunk"] >= 8 else 1, x["mae_h8"]))
    for i, row in enumerate(board):
        row["rank"] = i + 1
    df = pd.DataFrame(board)
    df.to_csv(args.out / "leaderboard.csv", index=False)
    (args.out / "benchmark_results.json").write_text(json.dumps({
        "protocol": {
            "primary": "cross-session: train 0813/0814/0815/0817, val 0818, test 0826",
            "extra_test": "0826-200 and 0902 held-out sessions",
            "inputs": "past 10 actions only (no images, no same-time state copy)",
            "normalisation": "train-session per-dim mean/std",
        },
        "truth": "teleop command target; no measured-joint or task-success claim",
        "baselines": base_metrics,
        "neural": rows,
        "rollout": roll,
        "latency": lat,
        "leaderboard": board,
    }, indent=2) + "\n")

    # ---- figures --------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": 0.25})

    fig, ax = plt.subplots(figsize=(9, 4.4))
    for key in [r["run_id"] for r in runs][:8]:
        p = args.run / "checkpoints" / key / "curves.npz"
        if p.is_file():
            z = np.load(p)
            ax.plot(z["epoch"], z["val_mse"], marker="o", ms=2, label=f"{key.split('-')[0]}-c{key.split('-c')[1].split('-')[0]}")
    ax.set_xlabel("epoch"); ax.set_ylabel("validation MSE (normalised)")
    ax.set_title("Learning curves"); ax.legend(fontsize=6, ncol=2)
    fig.tight_layout(); fig.savefig(args.figdir / "learning_curves.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.4))
    for k, v in roll.items():
        ax.plot(range(1, 101), v["mae_by_horizon"], label=k)
    ax.set_xlabel("rollout step"); ax.set_ylabel("MAE (rad / normalized)")
    ax.set_title("Autoregressive rollout error"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(args.figdir / "rollout_error.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4))
    top = df.head(12)
    ax.barh(range(len(top)), top["mae_h8"])
    ax.set_yticks(range(len(top)), [f"{r.model}-c{r.chunk}" for r in top.itertuples()], fontsize=7)
    ax.set_xlabel("MAE at horizon 8"); ax.set_title("Cross-session model leaderboard")
    fig.tight_layout(); fig.savefig(args.figdir / "leaderboard.png"); plt.close(fig)

    print(df[["rank", "model", "chunk", "mae_h1", "mae_h8", "moving_mae", "continuity"]].head(15).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
