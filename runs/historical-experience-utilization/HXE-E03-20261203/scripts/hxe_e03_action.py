#!/usr/bin/env python3
"""HXE-E03-A: action prediction on a state-ambiguous subset.

Compares state-only, action-history, wrist-vision and front-vision predictors on
the 0902 held-out set, with a pre-registered ambiguity subset defined by the
state-only error.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_backbone(device):
    from torchvision.models import ResNet18_Weights, resnet18

    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Identity()
    model.eval().to(device)
    return model


@torch.no_grad()
def extract(images, model, device, batch=64):
    out = []
    for i in range(0, len(images), batch):
        x = torch.from_numpy(images[i:i + batch]).permute(0, 3, 1, 2).float() / 255.0
        x = (x - MEAN) / STD
        out.append(model(x.to(device)).cpu().numpy())
    return np.concatenate(out, axis=0)


class MLP(nn.Module):
    def __init__(self, in_dim, out_dim=8 * 16, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x):
        return self.net(x)


def split_0826(z):
    labels, eps = z["label"], z["episode"]
    train_eps, test_eps = [], []
    for cls in range(3):
        e = sorted(set(int(x) for x in eps[labels == cls]))
        test_eps += e[::4]
        train_eps += [x for x in e if x not in set(e[::4])]
    return np.isin(eps, train_eps), np.isin(eps, test_eps)


def split_0902(z):
    labels, eps = z["label"], z["episode"]
    cal_eps, test_eps = [], []
    for cls in range(3):
        e = sorted(set(int(x) for x in eps[labels == cls]))
        if len(e) > 42:
            keep = np.linspace(0, len(e) - 1, 42).round().astype(int)
            e = [e[i] for i in keep]
        cal_eps += e[::2]
        test_eps += e[1::2]
    return np.isin(eps, cal_eps), np.isin(eps, test_eps)


def metrics(err_h1, err_h8, groups):
    return {
        "mae_h1": float(np.mean(err_h1)),
        "mae_h8": float(np.mean(err_h8)),
        "n": int(len(err_h8)),
        "bootstrap_mae_h8_95ci": bootstrap(err_h8, groups),
    }


def bootstrap(err, groups, n_boot=1000):
    err, groups = np.asarray(err), np.asarray(groups)
    uniq = np.unique(groups)
    rng = np.random.default_rng(0)
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([np.where(groups == g)[0] for g in pick])
        vals.append(float(np.mean(err[idx])))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def event_f1(pred, future, state):
    true_delta = future[:, -1, 15] - state[:, 15]
    pred_delta = pred[:, 7, 15] - state[:, 15]
    true_ev = np.where(true_delta < -0.1, 1, np.where(true_delta > 0.1, 2, 0))
    pred_ev = np.where(pred_delta < -0.1, 1, np.where(pred_delta > 0.1, 2, 0))
    return float(f1_score(true_ev, pred_ev, average="macro", zero_division=0))


def train_model(in_dim, Xtr, ytr, seed, device, *, epochs=50, batch=64, shuffle_wrist=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model = MLP(in_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    target = torch.from_numpy(ytr.reshape(len(ytr), -1)).float()
    Xtr = torch.from_numpy(Xtr).float()
    for _ in range(epochs):
        model.train()
        idx = torch.randperm(len(ytr))
        for i0 in range(0, len(idx), batch):
            sel = idx[i0:i0 + batch]
            xb = Xtr[sel].to(device)
            if shuffle_wrist is not None:
                # shuffle the wrist block (first 512 dimensions) within the batch
                perm = torch.randperm(len(sel))
                xb = xb.clone()
                xb[:, :512] = xb[perm, :512]
            loss = nn.functional.mse_loss(model(xb), target[sel].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    model.eval()
    return model


@torch.no_grad()
def predict(model, X, device):
    return model(torch.from_numpy(X).float().to(device)).cpu().numpy().reshape(len(X), 8, 16)


def ridge_predict(Xtr, ytr, Xte):
    reg = Ridge(alpha=1.0).fit(Xtr, ytr.reshape(len(ytr), -1))
    return reg.predict(Xte).reshape(len(Xte), 8, 16)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    z82 = np.load(args.cache_dir / "0826.npz")
    z90 = np.load(args.cache_dir / "0902.npz")
    tr82, te82 = split_0826(z82)
    _, te90 = split_0902(z90)

    model = load_backbone(args.device)
    f82 = {"wrist": extract(z82["wrist"], model, args.device),
           "front": extract(z82["front"], model, args.device)}
    f90 = {"wrist": extract(z90["wrist"], model, args.device),
           "front": extract(z90["front"], model, args.device)}

    scaler_state = StandardScaler().fit(z82["state"][tr82])
    scaler_hist = StandardScaler().fit(z82["history"][tr82])
    scaler_wrist = StandardScaler().fit(f82["wrist"][tr82])
    scaler_front = StandardScaler().fit(f82["front"][tr82])

    def inputs(kind, which):
        z = z82 if which == "train" else z90
        mask = tr82 if which == "train" else te90
        f = f82 if which == "train" else f90
        state = scaler_state.transform(z["state"][mask])
        hist = scaler_hist.transform(z["history"][mask])
        wrist = scaler_wrist.transform(f["wrist"][mask])
        front = scaler_front.transform(f["front"][mask])
        if kind == "state":
            return state
        if kind == "history":
            return hist
        if kind == "wrist_state":
            return np.concatenate([wrist, state], axis=1)
        if kind == "wrist_state_history":
            return np.concatenate([wrist, state, hist], axis=1)
        if kind == "front_state":
            return np.concatenate([front, state], axis=1)
        raise ValueError(kind)

    conditions = ["state", "history", "wrist_state", "wrist_state_history",
                  "front_state", "shuffled_wrist_state"]
    seeds = [0, 1, 2]
    ytr = z82["future"][tr82]
    yte = z90["future"][te90]
    results = {
        "protocol": "HXE-E03-A",
        "splits": {"train": int(tr82.sum()), "test": int(te90.sum())},
        "conditions": {},
        "ambiguous_primary": {},
        "ambiguous_pairs": {},
    }

    per_sample = {}
    per_sample_h1 = {}
    for cond in conditions:
        results["conditions"][cond] = []
        per_sample[cond] = []
        per_sample_h1[cond] = []
        for seed in seeds:
            base = "wrist_state" if cond == "shuffled_wrist_state" else cond
            Xtr = inputs(base, "train")
            Xte = inputs(base, "test")
            m = train_model(Xtr.shape[1], Xtr, ytr, seed, args.device,
                            shuffle_wrist=True if cond == "shuffled_wrist_state" else None)
            pred = predict(m, Xte, args.device)
            err_h1 = np.abs(pred[:, 0] - yte[:, 0]).mean(axis=1)
            err_h8 = np.abs(pred[:, 7] - yte[:, 7]).mean(axis=1)
            row = {"seed": seed, **metrics(err_h1, err_h8, z90["episode"][te90]),
                   "gripper_event_f1": event_f1(pred, yte, z90["state"][te90])}
            results["conditions"][cond].append(row)
            per_sample[cond].append(err_h8)
            per_sample_h1[cond].append(err_h1)
        per_sample[cond] = np.stack(per_sample[cond])  # [seeds, samples]
        per_sample_h1[cond] = np.stack(per_sample_h1[cond])

    # primary ambiguity: top quartile of the mean state-only h8 error
    state_err = per_sample["state"].mean(axis=0)
    threshold = float(np.percentile(state_err, 75))
    amb = state_err >= threshold
    results["ambiguous_primary"] = {
        "definition": "top quartile of mean state-only h8 error on the 0902 test set",
        "threshold": threshold,
        "samples": int(amb.sum()),
        "conditions": {
            cond: metrics(per_sample_h1[cond].mean(axis=0)[amb],
                          per_sample[cond].mean(axis=0)[amb],
                          z90["episode"][te90][amb])
            for cond in conditions
        },
    }

    # secondary: close cross-class state neighbours
    state_test = z90["state"][te90]
    s = StandardScaler().fit_transform(state_test)
    dist = np.linalg.norm(s[:, None, :] - s[None, :, :], axis=2)
    labels = z90["label"][te90]
    dist[labels[:, None] == labels[None, :]] = np.inf
    nn = dist.min(axis=1)
    pair_mask = nn <= np.percentile(nn, 10)
    results["ambiguous_pairs"] = {
        "definition": "nearest cross-class state neighbour below the 10th percentile distance",
        "threshold": float(np.percentile(nn, 10)),
        "samples": int(pair_mask.sum()),
        "conditions": {
            cond: metrics(per_sample_h1[cond].mean(axis=0)[pair_mask],
                          per_sample[cond].mean(axis=0)[pair_mask],
                          z90["episode"][te90][pair_mask])
            for cond in conditions
        },
    }

    # linear robustness controls: deterministic Ridge, no seed, same inputs
    results["linear_controls"] = {}
    for cond in ("state", "history", "wrist_state", "wrist_state_history", "front_state"):
        Xtr = inputs(cond, "train")
        Xte = inputs(cond, "test")
        pred = ridge_predict(Xtr, ytr, Xte)
        err_h1 = np.abs(pred[:, 0] - yte[:, 0]).mean(axis=1)
        err_h8 = np.abs(pred[:, 7] - yte[:, 7]).mean(axis=1)
        results["linear_controls"][cond] = {
            "full": metrics(err_h1, err_h8, z90["episode"][te90]),
            "ambiguous": metrics(err_h1[amb], err_h8[amb], z90["episode"][te90][amb]),
        }

    # verdict on the primary subset
    def ci(cond):
        return results["ambiguous_primary"]["conditions"][cond]["bootstrap_mae_h8_95ci"]

    verdict = {}
    for cond in ("wrist_state", "wrist_state_history"):
        hi = results["ambiguous_primary"]["conditions"][cond]
        base = results["ambiguous_primary"]["conditions"]["state"]
        verdict[cond] = {
            "mae_h8": hi["mae_h8"],
            "state_mae_h8": base["mae_h8"],
            "delta": base["mae_h8"] - hi["mae_h8"],
            "non_overlapping_ci": ci(cond)[1] < ci("state")[0],
        }
    verdict["shuffled_control"] = {
        "mae_h8": results["ambiguous_primary"]["conditions"]["shuffled_wrist_state"]["mae_h8"],
        "state_mae_h8": results["ambiguous_primary"]["conditions"]["state"]["mae_h8"],
    }
    results["verdict"] = verdict

    (args.out / "action.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(verdict, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
