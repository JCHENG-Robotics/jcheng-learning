#!/usr/bin/env python3
"""HXM-E02: Constant Velocity + learned residual action prediction.

Cross-session protocol from HXM-20261202: train 0813/0814/0815/0817, validate
0818, test 0826. Targets are deltas from the last observed action. Baselines are
recomputed at the same horizon. Three seeds per model/horizon.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml

HERE = Path(__file__).resolve().parent
HXM = HERE.parents[2] / "historical-experience-mining" / "HXM-20261202" / "scripts"
sys.path.insert(0, str(HXM))
from phase3_learning import EpisodeStore, MLP, TCN, TRAIN, VAL, TEST  # noqa: E402


def seed_all(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_ds(store, mean, std):
    class DS(torch.utils.data.Dataset):
        def __len__(self):
            return len(store)
        def __getitem__(self, i):
            x, y = store.get(i)
            return (torch.from_numpy(((x - mean) / std).astype(np.float32)),
                    torch.from_numpy(((y - x[-1]) / std).astype(np.float32)),
                    torch.from_numpy(x[-1].astype(np.float32)))
    return DS()


def train(model, tr, va, mean, std, out, epochs, batch=256, lr=1e-3, tag=""):
    ds = make_ds(tr, mean, std)
    dl = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=True, num_workers=0, drop_last=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = math.ceil(len(ds) / batch) * epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    best = {"val": 1e9, "epoch": -1}
    curves = []
    for ep in range(epochs):
        model.train(); tot = 0.0; n = 0
        for xb, yb, _ in dl:
            xb, yb = xb.to("cuda"), yb.to("cuda")
            loss = F.mse_loss(model(xb), yb.flatten(1))
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            tot += float(loss.item()) * len(xb); n += len(xb)
        model.eval(); vtot = 0.0; vn = 0
        with torch.no_grad():
            for i0 in range(0, min(len(va), 12000), 1024):
                idxs = list(range(i0, min(len(va), i0 + 1024, 12000)))
                xs, ys = [], []
                for j in idxs:
                    x, y = va.get(j); xs.append((x - mean) / std); ys.append((y - x[-1]) / std)
                xb = torch.from_numpy(np.stack(xs).astype(np.float32)).cuda()
                yb = torch.from_numpy(np.stack(ys).astype(np.float32)).cuda()
                vtot += float(F.mse_loss(model(xb), yb.flatten(1)).item()) * len(idxs); vn += len(idxs)
        val = vtot / max(vn, 1)
        curves.append({"epoch": ep, "train_mse": tot / max(n, 1), "val_mse": val})
        if val < best["val"]:
            best = {"val": val, "epoch": ep}
            torch.save({"state": model.state_dict(), "mean": mean, "std": std}, out / f"{tag}.pt")
        if ep - best["epoch"] >= 4:
            break
    return best, curves


def evaluate(model, store, mean, std, lower, upper, limit=40000):
    model.eval(); P, T, V = [], [], []
    n = min(limit, len(store))
    with torch.no_grad():
        for i0 in range(0, n, 1024):
            idxs = list(range(i0, min(n, i0 + 1024)))
            xs, ys, ls = [], [], []
            for j in idxs:
                x, y = store.get(j); xs.append((x - mean) / std); ys.append(y); ls.append(x[-1])
            xb = torch.from_numpy(np.stack(xs).astype(np.float32)).cuda()
            pred = model(xb).view(len(idxs), -1, 16).cpu().numpy() * std + np.stack(ls)[:, None, :]
            P.append(pred); T.append(np.stack(ys)); V.append(np.stack(ls))
    pred = np.clip(np.concatenate(P), lower, upper); true = np.concatenate(T); prev = np.concatenate(V)
    mae = np.abs(pred - true)
    return {"mae": float(mae.mean()), "mae_by_horizon": mae.mean(axis=(0, 2)).round(5).tolist(),
            "left_mae": float(mae[:, :, :7].mean()), "right_mae": float(mae[:, :, 8:15].mean()),
            "gripper_mae": float(mae[:, :, [7, 15]].mean()),
            "continuity": float(np.abs(pred[:, 0] - prev).mean()),
            "moving_mae": float(mae[np.linalg.norm(true[:, 0] - prev, axis=1) > 0.1].mean())}


def baselines(store, C, lower, upper, limit=40000):
    n = min(limit, len(store)); out = {}
    for name in ("cv", "zoh"):
        errs = []
        for i0 in range(0, n, 2048):
            idxs = list(range(i0, min(n, i0 + 2048)))
            x, y = store.batch(idxs)
            prev = x[:, -1]
            if name == "cv":
                dv = x[:, -1] - x[:, -2]
                p = np.stack([prev + dv * (k + 1) for k in range(C)], axis=1)
            else:
                p = np.repeat(prev[:, None], C, axis=1)
            p = np.clip(p, lower, upper)
            errs.append(np.abs(p - y))
        e = np.concatenate(errs)
        out[name] = {"mae": float(e.mean()), "mae_by_horizon": e.mean(axis=(0, 2)).round(5).tolist()}
    return out


def rollout(model, store, mean, std, lower, upper, steps=100, episodes=20, starts=4):
    model.eval(); errs = []
    for ep in range(min(episodes, len(store.actions))):
        a = store.actions[ep]
        if len(a) < 10 + steps + 1:
            continue
        for start in np.linspace(10, len(a) - steps - 1, starts).astype(int):
            ctx = a[start - 10:start].copy(); pred = []
            for _ in range(steps):
                xb = torch.from_numpy(((ctx[None] - mean) / std).astype(np.float32)).cuda()
                with torch.no_grad():
                    nxt = model(xb).view(1, -1, 16)[0, 0].cpu().numpy() * std + ctx[-1]
                nxt = np.clip(nxt, lower, upper)
                pred.append(nxt); ctx = np.vstack([ctx[1:], nxt])
            errs.append(np.abs(np.array(pred) - a[start:start + steps]))
    e = np.stack(errs)
    return {"mae_by_horizon": e.mean(axis=(0, 2)).round(5).tolist(),
            "h8": float(e[:, 7].mean()), "h16": float(e[:, 15].mean()),
            "h32": float(e[:, 31].mean()), "h100": float(e[:, 99].mean())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--profile", required=True, type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    prof = yaml.safe_load(args.profile.read_text())
    lower = np.array([j["lower"] for j in prof["joints"]]); upper = np.array([j["upper"] for j in prof["joints"]])
    seeds = [int(s) for s in args.seeds.split(",")]
    results = []
    for C in (8, 16, 32):
        tr = EpisodeStore(args.cache, TRAIN, stride=2, chunk=C, history=10)
        va = EpisodeStore(args.cache, VAL, stride=1, chunk=C, history=10)
        te = EpisodeStore(args.cache, TEST, stride=1, chunk=C, history=10)
        A = np.concatenate(tr.actions); mean = A.mean(axis=0); std = A.std(axis=0) + 1e-6
        base = baselines(te, C, lower, upper)
        for name in ("residual_tcn", "residual_mlp"):
            for seed in seeds:
                seed_all(seed)
                tag = f"{name}-c{C}-s{seed}"
                model = (TCN(16, C * 16, channels=128, levels=4) if "tcn" in name else
                         MLP(160, C * 16, hidden=256, layers=2)).cuda()
                best, curves = train(model, tr, va, mean, std, args.out, args.epochs, tag=tag)
                model.load_state_dict(torch.load(args.out / f"{tag}.pt", map_location="cuda", weights_only=False)["state"])
                model.eval()
                m = evaluate(model, te, mean, std, lower, upper)
                rec = {"model": name, "chunk": C, "seed": seed, "best_val_mse": best["val"],
                       "epochs": len(curves), "params": sum(p.numel() for p in model.parameters()),
                       "test": m, "baselines": base}
                if name == "residual_tcn":
                    rec["rollout"] = rollout(model, te, mean, std, lower, upper)
                results.append(rec)
                (args.out / "results.jsonl").open("a").write(json.dumps(rec) + "\n")
                print(tag, round(m["mae_by_horizon"][-1], 5), "cv", round(base["cv"]["mae_by_horizon"][-1], 5), flush=True)
        del tr, va, te
    # aggregate mean/std by model/chunk
    rows = []
    for (model, C), g in pd.DataFrame([{**r, "h_last": r["test"]["mae_by_horizon"][-1]} for r in results]).groupby(["model", "chunk"]):
        rows.append({"model": model, "chunk": int(C), "h_last_mean": float(g["h_last"].mean()),
                     "h_last_std": float(g["h_last"].std(ddof=1)) if len(g) > 1 else 0.0,
                     "seeds": int(len(g))})
    (args.out / "leaderboard.json").write_text(json.dumps({
        "protocol": "train 0813/0814/0815/0817, val 0818, test 0826; residual target y-last",
        "results": results, "aggregate": rows}, indent=2) + "\n")
    print(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
