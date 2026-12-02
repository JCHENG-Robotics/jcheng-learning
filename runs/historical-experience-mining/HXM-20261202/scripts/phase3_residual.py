#!/usr/bin/env python3
"""Follow-up: residual action prediction (predict delta from the last action).

Hypothesis from Phase 3: absolute-pose regression is dominated by persistence
and loses to constant velocity. A residual head should at least match CV and
may improve the multi-step horizon.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase3_learning import EpisodeStore, TCN, TRAIN, VAL, TEST  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)

    H, C = 10, 8
    tr = EpisodeStore(args.cache, TRAIN, stride=2, chunk=C, history=H)
    va = EpisodeStore(args.cache, VAL, stride=1, chunk=C, history=H)
    te = EpisodeStore(args.cache, TEST, stride=1, chunk=C, history=H)
    A = np.concatenate(tr.actions)
    mean = A.mean(axis=0); std = A.std(axis=0) + 1e-6

    class DS(torch.utils.data.Dataset):
        def __init__(self, store):
            self.store = store
        def __len__(self):
            return len(self.store)
        def __getitem__(self, i):
            x, y = self.store.get(i)
            last = x[-1]
            xn = (x - mean) / std
            # residual target normalised by the action std
            yn = (y - last) / std
            return torch.from_numpy(xn.astype(np.float32)), torch.from_numpy(yn.astype(np.float32)), torch.from_numpy(last.astype(np.float32))

    model = TCN(16, C * 16, channels=128, levels=4).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    dl = torch.utils.data.DataLoader(DS(tr), batch_size=256, shuffle=True, num_workers=0, drop_last=True)
    if not args.eval_only:
        steps = math.ceil(len(tr) / 256) * args.epochs
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        best = {"val": 1e9, "epoch": -1}
        curves = []
        for ep in range(args.epochs):
            model.train(); tot = 0.0; n = 0
            for xb, yb, _ in dl:
                xb, yb = xb.to(device), yb.to(device)
                loss = F.mse_loss(model(xb), yb.flatten(1))
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
                tot += float(loss.item()) * len(xb); n += len(xb)
            model.eval(); vtot = 0.0; vn = 0
            with torch.no_grad():
                for i0 in range(0, min(len(va), 20000), 1024):
                    idxs = list(range(i0, min(len(va), i0 + 1024, 20000)))
                    xs, ys = [], []
                    for j in idxs:
                        x, y, _ = DS(va)[j]; xs.append(x); ys.append(y)
                    xb = torch.stack(xs).to(device); yb = torch.stack(ys).to(device)
                    vtot += float(F.mse_loss(model(xb), yb.flatten(1)).item()) * len(idxs); vn += len(idxs)
            v = vtot / max(vn, 1)
            curves.append({"epoch": ep, "train_mse": tot / max(n, 1), "val_mse": v})
            print(f"residual tcn ep{ep} train {tot/max(n,1):.6f} val {v:.6f}", flush=True)
            if v < best["val"]:
                best = {"val": v, "epoch": ep}
                torch.save({"state": model.state_dict(), "mean": mean, "std": std}, args.out / "residual_tcn.pt")
            if ep - best["epoch"] >= 4:
                break

    if args.eval_only:
        best = {"val": None, "epoch": -1}
        curves = []
    # evaluate: residual + last action
    ck = torch.load(args.out / "residual_tcn.pt", map_location=device, weights_only=False)
    model.load_state_dict(ck["state"])
    mean, std = ck["mean"], ck["std"]
    model.eval()
    P, T, V = [], [], []
    with torch.no_grad():
        for i0 in range(0, min(len(te), 40000), 1024):
            idxs = list(range(i0, min(len(te), i0 + 1024, 40000)))
            xs, ys, ls = [], [], []
            for j in idxs:
                x, y = te.get(j); xs.append((x - mean) / std); ys.append(y); ls.append(x[-1])
            xb = torch.from_numpy(np.stack(xs).astype(np.float32)).to(device)
            pred = model(xb).view(len(idxs), C, 16).cpu().numpy() * std
            pred = pred + np.stack(ls)[:, None, :]
            P.append(pred); T.append(np.stack(ys)); V.append(np.stack(ls))
    pred = np.concatenate(P)
    true = np.concatenate(T); prev = np.concatenate(V)
    mae = np.abs(pred - true)
    res = {"mae": float(mae.mean()), "mae_by_horizon": mae.mean(axis=(0, 2)).round(5).tolist(),
           "left_mae": float(mae[:, :, :7].mean()), "right_mae": float(mae[:, :, 8:15].mean()),
           "gripper_mae": float(mae[:, :, [7, 15]].mean()),
           "continuity_delta": float(np.abs(pred[:, 0] - prev).mean()),
           "val_mse": best["val"], "epochs": len(curves)}
    (args.out / "residual_results.json").write_text(json.dumps(res, indent=2) + "\n")
    if curves:
        np.savez(args.out / "curves.npz", **{k: np.array([c[k] for c in curves]) for k in curves[0]})
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
