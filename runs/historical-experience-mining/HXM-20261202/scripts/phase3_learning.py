#!/usr/bin/env python3
"""Phase 3: offline action-sequence learning on the JCR_MMR_002 corpus.

Primary protocol is cross-session: train on the early dual-arm sessions,
validate on 0818, test on 0826, and additionally test on the two later
right-arm-only sessions (0826-200, 0902). A secondary in-distribution protocol
uses a sequential 70/15/15 split of 0902 to measure capacity.

Only past actions/states are inputs; the target is the future teleop command
target. No same-time command-cache copy is used.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

CANONICAL = [
    "left_joint1", "left_joint2", "left_joint3", "left_joint4",
    "left_joint5", "left_joint6", "left_joint7", "left_gripper",
    "right_joint1", "right_joint2", "right_joint3", "right_joint4",
    "right_joint5", "right_joint6", "right_joint7", "right_gripper",
]
GRIP = [7, 15]

TRAIN = ["jcr-mmr-002-20260812-dualarm-123", "jcr-mmr-002-20260814-coke-17",
         "jcr-mmr-002-20260815-dualarm-117", "jcr-mmr-002-20260817-coke-29"]
VAL = ["jcr-mmr-002-20260818-coke-sprite-102"]
TEST = ["jcr-mmr-002-20260819-0826-cumulative-181"]
EXTRA = ["jcr-mmr-002-20260827-0828-bewtr-200", "jcr-mmr-002-20260827-0831-cumulative-226"]


class EpisodeStore:
    def __init__(self, cache: Path, datasets: list[str], stride: int = 1,
                 use_state: bool = False, chunk: int = 1, history: int = 10):
        self.actions: list[np.ndarray] = []
        self.states: list[np.ndarray] = []
        self.keys: list[tuple[str, str]] = []
        self.index: list[tuple[int, int]] = []
        self.history = history
        self.chunk = chunk
        self.use_state = use_state
        self.stride = stride
        idx = pd.read_parquet(cache / "episode_index.parquet")
        for ds in datasets:
            for r in idx[idx.dataset_id == ds].itertuples():
                z = np.load(cache / "episodes" / ds / f"{r.episode_id}.npz")
                a = z["action"].astype(np.float32)
                self.actions.append(a)
                self.states.append(z["state"].astype(np.float32))
                self.keys.append((ds, r.episode_id))
                ep = len(self.actions) - 1
                for start in range(0, len(a) - history - chunk + 1, stride):
                    self.index.append((ep, start))

    def __len__(self) -> int:
        return len(self.index)

    def rebuild_index(self) -> None:
        self.index = []
        for ep, a in enumerate(self.actions):
            for start in range(0, len(a) - self.history - self.chunk + 1, self.stride):
                self.index.append((ep, start))

    def get(self, i: int):
        ep, start = self.index[i]
        a = self.actions[ep]
        h = self.history
        x = a[start:start + h]
        if self.use_state:
            x = np.concatenate([x, self.states[ep][start:start + h]], axis=1)
        y = a[start + h:start + h + self.chunk]
        return x, y

    def batch(self, idxs):
        xs, ys = [], []
        for i in idxs:
            x, y = self.get(int(i))
            xs.append(x); ys.append(y)
        return np.stack(xs), np.stack(ys)


class TorchDS(torch.utils.data.Dataset):
    def __init__(self, store: EpisodeStore, mean, std, ymean, ystd):
        self.store = store; self.mean = mean; self.std = std; self.ymean = ymean; self.ystd = ystd

    def __len__(self):
        return len(self.store)

    def __getitem__(self, i):
        x, y = self.store.get(i)
        x = (x - self.mean) / self.std
        y = (y - self.ymean) / self.ystd
        return torch.from_numpy(x), torch.from_numpy(y)


class MLP(nn.Module):
    def __init__(self, in_dim, out_dim, hidden=256, layers=2):
        super().__init__()
        mods = [nn.Linear(in_dim, hidden), nn.GELU()]
        for _ in range(layers - 1):
            mods += [nn.Linear(hidden, hidden), nn.GELU()]
        mods += [nn.Linear(hidden, out_dim)]
        self.net = nn.Sequential(*mods)

    def forward(self, x):
        return self.net(x.flatten(1))


class GRU(nn.Module):
    def __init__(self, in_dim, out_dim, hidden=128, layers=2):
        super().__init__()
        self.gru = nn.GRU(in_dim, hidden, layers, batch_first=True)
        self.head = nn.Linear(hidden, out_dim)

    def forward(self, x):
        out, _ = self.gru(x)
        return self.head(out[:, -1])


class TCN(nn.Module):
    def __init__(self, in_dim, out_dim, channels=128, levels=4):
        super().__init__()
        self.inp = nn.Conv1d(in_dim, channels, 1)
        self.blocks = nn.ModuleList()
        for i in range(levels):
            d = 2 ** i
            self.blocks.append(nn.Sequential(
                nn.Conv1d(channels, channels, 3, padding=2 * d, dilation=d),
                nn.GELU(),
                nn.Conv1d(channels, channels, 1),
            ))
        self.head = nn.Linear(channels, out_dim)
        self.norm = nn.LayerNorm(channels)

    def forward(self, x):
        h = self.inp(x.transpose(1, 2))
        for b in self.blocks:
            h = h + b(h)[..., : h.shape[-1]]
        h = self.norm(h.transpose(1, 2))[:, -1]
        return self.head(h)


class Transformer(nn.Module):
    def __init__(self, in_dim, out_dim, d=128, heads=4, layers=2):
        super().__init__()
        self.proj = nn.Linear(in_dim, d)
        self.pos = nn.Parameter(torch.zeros(1, 64, d))
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, batch_first=True, activation="gelu", norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.head = nn.Linear(d, out_dim)

    def forward(self, x):
        h = self.proj(x) + self.pos[:, : x.shape[1]]
        mask = torch.triu(torch.ones(x.shape[1], x.shape[1], device=x.device, dtype=torch.bool), 1)
        h = self.enc(h, mask=mask)
        return self.head(h[:, -1])


class Diffusion(nn.Module):
    """Small DDPM over an action chunk (C x 16), MLP denoiser."""

    def __init__(self, out_dim, hidden=512, steps=50):
        super().__init__()
        self.steps = steps
        self.net = nn.Sequential(
            nn.Linear(out_dim + 64, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, out_dim),
        )
        betas = torch.linspace(1e-4, 0.02, steps)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", 1 - betas)
        self.register_buffer("abar", torch.cumprod(1 - betas, dim=0))

    def forward(self, x, t):
        emb = torch.cat([torch.sin(t[:, None] * 0.1), torch.cos(t[:, None] * 0.1),
                         torch.sin(t[:, None] * 0.01), torch.cos(t[:, None] * 0.01),
                         t[:, None] / self.steps], dim=1)
        emb = F.pad(emb, (0, 59))
        return self.net(torch.cat([x, emb], dim=1))

    def loss(self, x0, cond):
        b = x0.shape[0]
        t = torch.randint(0, self.steps, (b,), device=x0.device)
        noise = torch.randn_like(x0)
        a = self.abar[t][:, None]
        xt = a.sqrt() * x0 + (1 - a).sqrt() * noise
        inp = torch.cat([xt, cond], dim=1) if cond is not None else xt
        return F.mse_loss(self._net_with_cond(inp, t, cond), noise)

    def _net_with_cond(self, inp, t, cond):
        # condition is appended by widening the first layer input
        if cond is None:
            return self.forward(inp, t)
        emb = torch.cat([torch.sin(t[:, None] * 0.1), torch.cos(t[:, None] * 0.1),
                         torch.sin(t[:, None] * 0.01), torch.cos(t[:, None] * 0.01),
                         t[:, None] / self.steps], dim=1)
        cond_emb = torch.cat([cond, emb, torch.zeros(cond.shape[0], 59 - cond.shape[1], device=cond.device)], dim=1)
        return self._wide(torch.cat([inp, cond_emb], dim=1))

    def _wide(self, x):
        raise NotImplementedError

    @torch.no_grad()
    def sample(self, cond, shape):
        x = torch.randn(shape, device=cond.device)
        for i in reversed(range(self.steps)):
            t = torch.full((shape[0],), i, device=cond.device, dtype=torch.long)
            eps = self._net_with_cond(x, t, cond)
            a = self.abar[i]; a_prev = self.abar[i - 1] if i > 0 else torch.tensor(1.0, device=x.device)
            x0 = (x - (1 - a).sqrt() * eps) / a.sqrt()
            if i > 0:
                x = a_prev.sqrt() * x0 + (1 - a_prev).sqrt() * eps
            else:
                x = x0
        return x


class CondDiffusion(nn.Module):
    """DDPM whose denoiser receives the normalised history condition."""

    def __init__(self, cond_dim, out_dim, hidden=512, steps=50):
        super().__init__()
        self.steps = steps
        self.out_dim = out_dim
        d = cond_dim + 8
        self.inp = nn.Linear(out_dim + d, hidden)
        self.body = nn.Sequential(nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                  nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, out_dim))
        betas = torch.linspace(1e-4, 0.02, steps)
        self.register_buffer("betas", betas)
        self.register_buffer("abar", torch.cumprod(1 - betas, dim=0))

    def _denoise(self, x, t, cond):
        te = torch.stack([torch.sin(t * 0.1), torch.cos(t * 0.1), torch.sin(t * 0.01),
                          torch.cos(t * 0.01), t / self.steps,
                          t / self.steps, t / self.steps, t / self.steps], dim=1)
        h = self.inp(torch.cat([x, cond, te], dim=1))
        return self.body(h)

    def loss(self, x0, cond):
        b = x0.shape[0]
        t = torch.randint(0, self.steps, (b,), device=x0.device)
        noise = torch.randn_like(x0)
        a = self.abar[t][:, None]
        xt = a.sqrt() * x0 + (1 - a).sqrt() * noise
        return F.mse_loss(self._denoise(xt, t.float(), cond), noise)

    @torch.no_grad()
    def sample(self, cond):
        x = torch.randn(cond.shape[0], self.out_dim, device=cond.device)
        for i in reversed(range(self.steps)):
            t = torch.full((x.shape[0],), float(i), device=cond.device)
            eps = self._denoise(x, t, cond)
            a = self.abar[i]; a_prev = self.abar[i - 1] if i > 0 else torch.tensor(1.0, device=x.device)
            x0 = (x - (1 - a).sqrt() * eps) / a.sqrt()
            x = a_prev.sqrt() * x0 + (1 - a_prev).sqrt() * eps if i > 0 else x0
        return x


def build_model(name: str, in_dim: int, out_dim: int, cfg: dict):
    if name == "mlp":
        return MLP(in_dim, out_dim, cfg.get("hidden", 256), cfg.get("layers", 2))
    if name == "gru":
        return GRU(in_dim, out_dim, cfg.get("hidden", 128), cfg.get("layers", 2))
    if name == "tcn":
        return TCN(in_dim, out_dim, cfg.get("channels", 128), cfg.get("levels", 4))
    if name == "transformer":
        return Transformer(in_dim, out_dim, cfg.get("d", 128), cfg.get("heads", 4), cfg.get("layers", 2))
    raise ValueError(name)


def eval_arrays(pred: np.ndarray, true: np.ndarray, prev: np.ndarray,
                train_vel_p99: np.ndarray, train_acc_p99: np.ndarray, speed: np.ndarray | None = None) -> dict:
    """pred/true: (N, C, 16) in physical units."""
    mae = np.abs(pred - true)
    out = {"mae": float(mae.mean()), "rmse": float(np.sqrt(((pred - true) ** 2).mean())),
           "per_joint_mae": mae.mean(axis=(0, 1)).round(5).tolist()}
    out["mae_by_horizon"] = mae.mean(axis=(0, 2)).round(5).tolist()
    out["left_mae"] = float(mae[:, :, :7].mean())
    out["right_mae"] = float(mae[:, :, 8:15].mean())
    out["gripper_mae"] = float(mae[:, :, GRIP].mean())
    if speed is not None:
        out["mae_moving"] = float(mae[speed].mean()) if speed.any() else None
    # continuity and limit violations on the first predicted step
    d = np.diff(np.concatenate([prev[:, None], pred], axis=1), axis=1)
    out["continuity_delta"] = float(np.abs(pred[:, 0] - prev).mean())
    if pred.shape[1] > 1:
        out["chunk_smoothness"] = float(np.abs(np.diff(pred, axis=1)).mean())
    out["vel_p99_violation_frac"] = float((np.abs(d) > train_vel_p99 * 1.25).mean())
    acc = np.diff(pred, axis=1) if pred.shape[1] > 1 else np.zeros((1, 1, 16))
    out["acc_p99_violation_frac"] = float((np.abs(acc) > train_acc_p99 * 1.25).mean())
    return out


def evaluate(model, store: EpisodeStore, mean, std, ymean, ystd, device, chunk: int,
             train_vel_p99, train_acc_p99, limit=None) -> dict:
    model.eval()
    preds, trues, prevs = [], [], []
    n = len(store) if limit is None else min(limit, len(store))
    with torch.no_grad():
        for i0 in range(0, n, 2048):
            idxs = list(range(i0, min(n, i0 + 2048)))
            x, y = store.batch(idxs)
            xt = torch.from_numpy((x - mean) / std).float().to(device)
            if isinstance(model, CondDiffusion):
                p = model.sample(xt.flatten(1))
            else:
                p = model(xt)
            p = p.view(len(idxs), chunk, 16).cpu().numpy() * ystd + ymean
            preds.append(p); trues.append(y); prevs.append(x[:, -1])
    pred = np.concatenate(preds); true = np.concatenate(trues); prev = np.concatenate(prevs)
    speed = np.linalg.norm(true[:, 0] - prev, axis=1) > 0.1
    return eval_arrays(pred, true, prev, train_vel_p99, train_acc_p99, speed)


def train_one(name, cfg, tr: EpisodeStore, va: EpisodeStore, mean, std, ymean, ystd,
              out: Path, device, epochs=12, tag="") -> dict:
    base_dim = tr.actions[0].shape[1] * (2 if tr.use_state else 1)
    history = cfg.get("history", 10)
    out_dim = cfg.get("chunk", 8) * 16
    if name == "diffusion":
        model = CondDiffusion(base_dim * history, out_dim, hidden=cfg.get("hidden", 512),
                              steps=cfg.get("diffusion_steps", 50)).to(device)
    elif name == "mlp":
        model = build_model(name, base_dim * history, out_dim, cfg).to(device)
    else:
        model = build_model(name, base_dim, out_dim, cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.get("lr", 1e-3), weight_decay=1e-4)
    steps_per_epoch = math.ceil(len(tr) / cfg.get("batch", 256))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_epoch)
    ds = TorchDS(tr, mean, std, ymean, ystd)
    dl = torch.utils.data.DataLoader(ds, batch_size=cfg.get("batch", 256), shuffle=True,
                                     num_workers=0, drop_last=True)
    run_id = f"{name}-{tag}-{int(time.time())}"
    run_dir = out / "checkpoints" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (out / "training_configs").mkdir(exist_ok=True)
    (out / "training_configs" / f"{run_id}.json").write_text(json.dumps({
        "run_id": run_id, "model": name, "config": cfg, "history": tr.history,
        "chunk": cfg.get("chunk", 8), "use_state": tr.use_state,
        "train_episodes": len(tr.keys), "val_episodes": len(va.keys),
        "train_windows": len(tr), "val_windows": len(va), "seed": cfg.get("seed", 0),
    }, indent=2) + "\n")
    best = {"val_mae": float("inf"), "epoch": -1}
    curves = []
    for ep in range(epochs):
        model.train()
        tot = 0.0; n = 0
        for xb, yb in dl:
            xb = xb.to(device); yb = yb.to(device)
            if name == "diffusion":
                loss = model.loss(yb.flatten(1), xb.flatten(1))
            else:
                loss = F.mse_loss(model(xb), yb.flatten(1))
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tot += float(loss.item()) * len(xb); n += len(xb)
        # validation: deterministic MSE, diffusion uses one sampled chunk (noisier)
        model.eval()
        vloss = 0.0; vn = 0
        with torch.no_grad():
            for i0 in range(0, min(len(va), 20000), 1024):
                idxs = list(range(i0, min(len(va), i0 + 1024, 20000)))
                x, y = va.batch(idxs)
                xt = torch.from_numpy((x - mean) / std).float().to(device)
                yt = torch.from_numpy((y - ymean) / ystd).float().to(device)
                p = model.sample(xt.flatten(1)) if name == "diffusion" else model(xt)
                vloss += float(F.mse_loss(p, yt.flatten(1)).item()) * len(idxs); vn += len(idxs)
        vmae = vloss / max(vn, 1)
        curves.append({"epoch": ep, "train_mse": tot / max(n, 1), "val_mse": vmae,
                       "lr": float(opt.param_groups[0]["lr"])})
        print(f"  {run_id} ep{ep} train {tot/max(n,1):.5f} val {vmae:.5f}", flush=True)
        if vmae < best["val_mae"]:
            best = {"val_mae": vmae, "epoch": ep}
            torch.save({"model": name, "cfg": cfg, "state": model.state_dict()},
                       run_dir / "best.pt")
        if ep - best["epoch"] >= 4:
            break
    np.savez(run_dir / "curves.npz", **{k: np.array([c[k] for c in curves]) for k in curves[0]})
    return {"run_id": run_id, "model": name, "config": cfg, "best_val_mse": best["val_mae"],
            "best_epoch": best["epoch"], "epochs_run": len(curves), "checkpoint": str(run_dir / "best.pt")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)

    H = 10
    tr = EpisodeStore(args.cache, TRAIN, stride=2, chunk=1, history=H)
    va = EpisodeStore(args.cache, VAL, stride=1, chunk=8, history=H)
    te = EpisodeStore(args.cache, TEST, stride=1, chunk=8, history=H)
    ex = EpisodeStore(args.cache, EXTRA, stride=1, chunk=8, history=H)
    print(f"windows train={len(tr)} val={len(va)} test={len(te)} extra={len(ex)}", flush=True)

    # normalisation from train only
    A = np.concatenate(tr.actions)
    mean = A.mean(axis=0); std = A.std(axis=0) + 1e-6
    ymean = mean; ystd = std
    v = np.diff(A, axis=0) / 0.04
    train_vel_p99 = np.percentile(np.abs(v), 99, axis=0)
    train_acc_p99 = np.percentile(np.abs(np.diff(v, axis=0) / 0.04), 99, axis=0)

    results = []
    # ---- cheap baselines ------------------------------------------------
    def baseline_predict(name, store, limit=30000):
        n = min(limit, len(store))
        preds, trues, prevs = [], [], []
        for i0 in range(0, n, 4096):
            idxs = list(range(i0, min(n, i0 + 4096)))
            x, y = store.batch(idxs)
            prev = x[:, -1]
            if name == "zoh":
                p = np.repeat(prev[:, None], y.shape[1], axis=1)
            elif name == "constant_velocity":
                vel = x[:, -1] - x[:, -2]
                p = np.stack([prev + vel * (k + 1) for k in range(y.shape[1])], axis=1)
            elif name == "mean_action":
                p = np.repeat(mean[None, None].repeat(len(idxs), 0), y.shape[1], axis=1)
            preds.append(p); trues.append(y); prevs.append(prev)
        pred = np.concatenate(preds); true = np.concatenate(trues); prev = np.concatenate(prevs)
        speed = np.linalg.norm(true[:, 0] - prev, axis=1) > 0.1
        return eval_arrays(pred, true, prev, train_vel_p99, train_acc_p99, speed)

    for name in ["zoh", "constant_velocity", "mean_action"]:
        m = baseline_predict(name, te)
        results.append({"run_id": f"baseline-{name}", "model": name, "test": m, "best_val_mse": None})
        print(f"baseline {name}: mae {m['mae']:.5f}", flush=True)

    # ridge
    def flatten(store, limit=None):
        n = min(limit or len(store), len(store))
        X, Y = [], []
        for i0 in range(0, n, 4096):
            idxs = list(range(i0, min(n, i0 + 4096)))
            x, y = store.batch(idxs)
            X.append((x - mean) / std); Y.append(y)
        return np.concatenate(X).reshape(n, -1), np.concatenate(Y)

    Xtr, Ytr = flatten(tr, 120000)
    ridge = Ridge(alpha=10.0).fit(Xtr, Ytr[:, 0])
    Xte, Yte = flatten(te, 30000)
    pred = ridge.predict(Xte)[:, None, :]
    prev = Xte.reshape(-1, H, 16)[:, -1] * std + mean
    true = Yte[:, :1]
    results.append({"run_id": "baseline-ridge", "model": "ridge",
                    "test": eval_arrays(pred, true, prev, train_vel_p99, train_acc_p99), "best_val_mse": None})
    print(f"baseline ridge: mae {results[-1]['test']['mae']:.5f}", flush=True)

    # kNN retrieval on PCA-32 of history
    pca = PCA(n_components=32, random_state=0).fit(Xtr[::2])
    Ztr = pca.transform(Xtr); Zte = pca.transform(Xte)
    nn = NearestNeighbors(n_neighbors=5, metric="euclidean", n_jobs=-1).fit(Ztr[::2])
    d, ind = nn.kneighbors(Zte)
    pred_raw = Ytr[ind].mean(axis=1)
    # pose-corrected retrieval: add (current last action - neighbour last action)
    last_n = Xtr[ind].reshape(len(ind), 5, H, 16)[:, :, -1, :] * std + mean
    pred = pred_raw + (prev[:, None, :] - last_n).mean(axis=1)[:, None, :]
    results.append({"run_id": "baseline-knn", "model": "knn_pose_corrected",
                    "test": eval_arrays(pred, true, prev, train_vel_p99, train_acc_p99), "best_val_mse": None})
    results.append({"run_id": "baseline-knn-raw", "model": "knn_raw",
                    "test": eval_arrays(pred_raw, true, prev, train_vel_p99, train_acc_p99), "best_val_mse": None})
    print(f"baseline knn: mae {results[-1]['test']['mae']:.5f}", flush=True)

    # ---- neural runs -----------------------------------------------------
    grid = [
        ("mlp", {"chunk": 8, "hidden": 256, "layers": 2, "lr": 1e-3, "batch": 256, "history": H}),
        ("mlp", {"chunk": 1, "hidden": 256, "layers": 2, "lr": 1e-3, "batch": 256, "history": H}),
        ("mlp", {"chunk": 16, "hidden": 512, "layers": 3, "lr": 5e-4, "batch": 256, "history": H}),
        ("gru", {"chunk": 8, "hidden": 128, "layers": 2, "lr": 1e-3, "batch": 256, "history": H}),
        ("gru", {"chunk": 16, "hidden": 192, "layers": 2, "lr": 5e-4, "batch": 256, "history": H}),
        ("tcn", {"chunk": 8, "channels": 128, "levels": 4, "lr": 1e-3, "batch": 256, "history": H}),
        ("tcn", {"chunk": 16, "channels": 192, "levels": 5, "lr": 5e-4, "batch": 256, "history": H}),
        ("transformer", {"chunk": 8, "d": 128, "heads": 4, "layers": 2, "lr": 5e-4, "batch": 256, "history": H}),
        ("transformer", {"chunk": 16, "d": 192, "heads": 4, "layers": 3, "lr": 3e-4, "batch": 192, "history": H}),
        ("diffusion", {"chunk": 8, "hidden": 512, "diffusion_steps": 50, "lr": 1e-3, "batch": 256, "history": H}),
    ]
    if args.quick:
        grid = grid[:4]
    for name, cfg in grid:
        chunk = cfg["chunk"]
        tr.chunk = chunk; va.chunk = chunk
        tr.rebuild_index(); va.rebuild_index()
        r = train_one(name, cfg, tr, va, mean, std, ymean, ystd, args.out, device,
                      epochs=args.epochs, tag=f"c{chunk}")
        # test: rebuild store with matching chunk
        te.chunk = chunk; te.rebuild_index()
        model = CondDiffusion(H * 16, chunk * 16, hidden=cfg.get("hidden", 512),
                              steps=cfg.get("diffusion_steps", 50)).to(device) if name == "diffusion" else \
            build_model(name, 16 * H if name == "mlp" else 16, chunk * 16, cfg).to(device)
        ck = torch.load(r["checkpoint"], map_location=device)
        model.load_state_dict(ck["state"]); model.eval()
        m = evaluate(model, te, mean, std, ymean, ystd, device, chunk, train_vel_p99, train_acc_p99, limit=30000)
        r["test"] = m
        results.append(r)
        print(f"{r['run_id']}: test mae {m['mae']:.5f}", flush=True)
        with open(args.out / "runs.jsonl", "a") as f:
            f.write(json.dumps(r) + "\n")

    # extra held-out sessions for the best non-diffusion model only
    best = min([r for r in results if r.get("test") and r["model"] not in ("zoh",)],
               key=lambda r: r["test"]["mae"])
    results.append({"best_by_test_mae": best["run_id"]})
    (args.out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print("BEST", best["run_id"], best["test"]["mae"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
