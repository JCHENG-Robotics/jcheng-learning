#!/usr/bin/env python3
"""HXE-E01: when does vision matter? Pre-registered ablation.

Runs after HXE_E01_PROTOCOL.json is frozen. Everything is offline; the JCR_MMR_002
state is a command cache and the labels are task strings, not measured success.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score

LABELS = {"BE WTR": 0, "Coca-Cola": 1, "Sprite": 2}


def label_of(task: str):
    for key, value in LABELS.items():
        if key in task:
            return value
    return None


class CNN(nn.Module):
    def __init__(self, out_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.out = nn.Linear(128, out_dim)

    def forward(self, x):
        return self.out(self.net(x).flatten(1))


class VisionPolicy(nn.Module):
    def __init__(self, out_dim=8 * 16, hidden=256):
        super().__init__()
        self.front = CNN(128); self.wrist = CNN(128)
        self.head = nn.Sequential(nn.Linear(256 + 16, hidden), nn.ReLU(),
                                  nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, out_dim))

    def forward(self, front, wrist, state):
        return self.head(torch.cat([self.front(front), self.wrist(wrist), state], dim=1))


class StateMLP(nn.Module):
    def __init__(self, out_dim=8 * 16, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(16, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, out_dim))
    def forward(self, state):
        return self.net(state)


class HistoryMLP(nn.Module):
    def __init__(self, out_dim=8 * 16, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(160, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, out_dim))
    def forward(self, hist):
        return self.net(hist.flatten(1))


def images(npz, key):
    x = npz[key].astype(np.float32) / 255.0
    return torch.from_numpy(x).permute(0, 3, 1, 2)


def events(action, state):
    """Gripper event in the next 8 actions and arm selection from motion."""
    dv = action[:, 7] - state[:, 7]  # left gripper (unused in later sessions)
    rv = action[:, 15] - state[:, 15]
    ev = np.zeros(len(action), dtype=np.int64)  # 0 none, 1 close, 2 open
    ev[rv < -0.1] = 1
    ev[rv > 0.1] = 2
    left = np.linalg.norm(action[:, :7] - state[:, :7], axis=1)
    right = np.linalg.norm(action[:, 8:15] - state[:, 8:15], axis=1)
    arm = (right > left).astype(np.int64)
    direction = (np.sign((action[:, 8:15] - state[:, 8:15]).sum(axis=1)) > 0).astype(np.int64)
    return ev, arm, direction


def train_loop(model, tensors, target, *, epochs, batch, seed, permute_images=False):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    n = len(target)
    for ep in range(epochs):
        model.train(); idx = torch.randperm(n)
        for i0 in range(0, n, batch):
            sel = idx[i0:i0 + batch]
            if permute_images:
                sel_img = sel[torch.randperm(len(sel))]
            else:
                sel_img = sel
            if isinstance(model, VisionPolicy):
                pred = model(tensors["front"][sel_img], tensors["wrist"][sel_img], tensors["state"][sel])
            elif isinstance(model, StateMLP):
                pred = model(tensors["state"][sel])
            else:
                pred = model(tensors["history"][sel])
            loss = F.mse_loss(pred, target[sel].reshape(len(sel), -1))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    return model


def eval_policy(model, t, y, *, shuffle_images=False):
    model.eval()
    with torch.no_grad():
        if shuffle_images:
            perm = torch.randperm(len(y))
            if isinstance(model, VisionPolicy):
                p = model(t["front"][perm], t["wrist"][perm], t["state"])
            else:
                p = model(t["state"])
        elif isinstance(model, VisionPolicy):
            p = model(t["front"], t["wrist"], t["state"])
        elif isinstance(model, StateMLP):
            p = model(t["state"])
        else:
            p = model(t["history"])
    p = p.reshape(len(y), 8, 16).numpy()
    y_np = y.numpy()
    err = np.abs(p - y_np)
    ev_t, arm_t, dir_t = events(y_np.reshape(-1, 8, 16)[:, -1], t["state"].numpy())
    ev_p, arm_p, dir_p = events(p[:, -1], t["state"].numpy())
    return {
        "mae_h1": float(err[:, 0].mean()), "mae_h8": float(err[:, -1].mean()),
        "gripper_f1": float(f1_score(ev_t, ev_p, average="macro", zero_division=0)),
        "arm_acc": float((arm_t == arm_p).mean()),
        "direction_acc": float((dir_t == dir_p).mean()),
        "true_event_counts": {str(k): int(v) for k, v in Counter(ev_t).items()},
    }


def object_metrics(y_true, y_pred):
    return {"macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "accuracy": float((np.array(y_true) == np.array(y_pred)).mean())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True, type=Path)
    ap.add_argument("--jcr-mmr-002-cache", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--epochs", type=int, default=30)
    args = ap.parse_args(); args.out.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",")]
    z0826 = np.load(args.cache_dir / "0826.npz")
    z200 = np.load(args.cache_dir / "0826-200.npz")
    z0902 = np.load(args.cache_dir / "0902.npz")
    results = {"protocol": "HXE-E01", "seeds": seeds, "object": [], "action": []}

    # ---------- object semantics ----------
    def obj_split(zn, dataset):
        labels = np.array([label_of(t) if label_of(t) is not None else -1 for t in zn["task"]])
        keep = labels >= 0
        eps = zn["episode"][keep]
        ep_list = sorted(set(int(e) for e in eps))
        test_eps = {e for i, e in enumerate(ep_list) if i % 4 == 0}
        train_mask = keep & np.array([int(e) not in test_eps for e in zn["episode"]])
        test_mask = keep & np.array([int(e) in test_eps for e in zn["episode"]])
        return (images(zn, "front")[train_mask], labels[train_mask],
                images(zn, "front")[test_mask], labels[test_mask])
    tr_x, tr_y, te_x, te_y = obj_split(z0826, "0826")
    cr_labels = np.array([label_of(t) if label_of(t) is not None else -1 for t in z0902["task"]])
    cr_all = cr_labels >= 0
    cr_x, cr_y = images(z0902, "front")[cr_all], cr_labels[cr_all]
    tr_y_t = torch.from_numpy(tr_y).long()
    majority = Counter(tr_y).most_common(1)[0][0]
    results["object_majority"] = {**object_metrics(te_y, [majority] * len(te_y)),
                                  **{f"cross_{k}": v for k, v in object_metrics(cr_y, [majority] * len(cr_y)).items()}}
    for seed in seeds:
        for cond in ("vision", "shuffled"):
            torch.manual_seed(seed)
            model = CNN(3)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
            for ep in range(args.epochs):
                model.train(); idx = torch.randperm(len(tr_y))
                for i0 in range(0, len(idx), 64):
                    sel = idx[i0:i0 + 64]
                    img_sel = sel[torch.randperm(len(sel))] if cond == "shuffled" else sel
                    loss = F.cross_entropy(model(tr_x[img_sel]), tr_y_t[sel])
                    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            model.eval()
            with torch.no_grad():
                pt = model(te_x).argmax(1).numpy(); pc = model(cr_x).argmax(1).numpy()
            results["object"].append({"seed": seed, "condition": cond,
                                      "test": object_metrics(te_y, pt),
                                      "cross": object_metrics(cr_y, pc)})

    # ---------- action / events ----------
    def action_data(zn, dataset, ep_lo, ep_hi):
        mask = (zn["episode"] >= ep_lo) & (zn["episode"] <= ep_hi)
        idx = np.where(mask)[0]; kept, hist, target = [], [], []
        for i in idx:
            ep = int(zn["episode"][i]); frame = int(zn["frame"][i])
            native = np.load(args.jcr_mmr_002_cache / "episodes" / dataset / f"ep_{ep:04d}.npz")["action"].astype(np.float32)
            j = frame - 1
            if j < 10 or j + 8 >= len(native):
                continue
            kept.append(i); hist.append(native[j - 10:j].reshape(-1)); target.append(native[j:j + 8])
        kept = np.array(kept)
        return {"front": images(zn, "front")[kept], "wrist": images(zn, "wrist")[kept],
                "state": torch.from_numpy(zn["state"][kept]), "history": torch.from_numpy(np.stack(hist))}, \
               torch.from_numpy(np.stack(target))
    tr_t, tr_y8 = action_data(z200, "jcr-mmr-002-20260827-0828-bewtr-200", 0, 179)
    te_t, te_y8 = action_data(z200, "jcr-mmr-002-20260827-0828-bewtr-200", 180, 199)
    cr_t, cr_y8 = action_data(z0902, "jcr-mmr-002-20260827-0831-cumulative-226", 0, 19)
    results["action_samples"] = {"train": len(tr_y8), "test": len(te_y8), "cross": len(cr_y8)}
    for seed in seeds:
        for cond in ("vision", "no_vision", "shuffled_vision", "action_history"):
            if cond == "vision":
                model = VisionPolicy(); tensors = tr_t; perm = False
            elif cond == "no_vision":
                model = StateMLP(); tensors = tr_t; perm = False
            elif cond == "shuffled_vision":
                model = VisionPolicy(); tensors = tr_t; perm = True
            else:
                model = HistoryMLP(); tensors = tr_t; perm = False
            train_loop(model, tensors, tr_y8, epochs=args.epochs, batch=128, seed=seed, permute_images=perm)
            test = eval_policy(model, te_t, te_y8)
            cross = eval_policy(model, cr_t, cr_y8)
            shuffled_eval = eval_policy(model, te_t, te_y8, shuffle_images=True) if cond == "vision" else None
            results["action"].append({"seed": seed, "condition": cond, "test": test, "cross": cross,
                                      "shuffled_eval": shuffled_eval})
            print(cond, seed, "h8", round(test["mae_h8"], 4), "event_f1", round(test["gripper_f1"], 3), flush=True)
    def mean_std(vals):
        return float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    verdicts = []
    normal_obj = [r["test"]["macro_f1"] for r in results["object"] if r["condition"] == "vision"]
    shuffled_obj = [r["test"]["macro_f1"] for r in results["object"] if r["condition"] == "shuffled"]
    if normal_obj and shuffled_obj:
        nm, ns = mean_std(normal_obj); sm, ss = mean_std(shuffled_obj)
        if nm - ns > sm + ss:
            verdicts.append(f"object semantics: vision {nm:.3f}±{ns:.3f} vs shuffled {sm:.3f}±{ss:.3f} (non-overlapping)")
        else:
            verdicts.append(f"object semantics: no non-overlapping advantage ({nm:.3f}±{ns:.3f} vs {sm:.3f}±{ss:.3f})")
    for metric, key in [("gripper F1", "gripper_f1"), ("arm accuracy", "arm_acc")]:
        vis = [r["test"][key] for r in results["action"] if r["condition"] == "vision"]
        base = [r["test"][key] for r in results["action"] if r["condition"] in ("no_vision", "shuffled_vision")]
        if vis and base:
            vm, vs = mean_std(vis); bm, bs = mean_std(base)
            if vm - vs > bm + bs:
                verdicts.append(f"{metric}: vision {vm:.3f}±{vs:.3f} vs control {bm:.3f}±{bs:.3f} (non-overlapping)")
            else:
                verdicts.append(f"{metric}: no non-overlapping advantage ({vm:.3f}±{vs:.3f} vs {bm:.3f}±{bs:.3f})")
    results["verdict"] = "; ".join(verdicts) if verdicts else "inconclusive (samples/seeds)"
    (args.out / "vision_contribution.json").write_text(json.dumps(results, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
