#!/usr/bin/env python3
"""HXM-E03 no-vision controls: state-only and action-history action chunking.

Same 0826-200 episode split as the full ACT run (train 0-179, test 180-199;
cross-session 0902 0-19). No images, no video decode.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "historical-experience-mining" / "HXM-20261202" / "scripts"))
from phase3_learning import MLP  # noqa: E402


def load_episodes(cache: Path, dataset: str, episodes: list[int]):
    idx = __import__("pandas").read_parquet(cache / "episode_index.parquet")
    rows = idx[(idx.dataset_id == dataset) & idx.episode_id.str.extract(r"(\d+)")[0].astype(int).isin(episodes)]
    out = []
    for r in rows.itertuples():
        z = np.load(cache / "episodes" / dataset / f"{r.episode_id}.npz")
        out.append((z["action"].astype(np.float32), z["state"].astype(np.float32)))
    return out


def windows(eps, H=10, C=8, stride=4):
    X, Y = [], []
    for a, s in eps:
        for i in range(0, len(a) - H - C + 1, stride):
            X.append(np.concatenate([a[i:i + H], s[i:i + H]], axis=1))
            Y.append(a[i + H:i + H + C])
    return np.stack(X), np.stack(Y)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--steps", type=int, default=5000)
    args = ap.parse_args(); args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    H, C = 10, 8
    train = load_episodes(args.cache, "jcr-mmr-002-20260827-0828-bewtr-200", list(range(180)))
    test = load_episodes(args.cache, "jcr-mmr-002-20260827-0828-bewtr-200", list(range(180, 200)))
    cross = load_episodes(args.cache, "jcr-mmr-002-20260827-0831-cumulative-226", list(range(20)))
    A = np.concatenate([a for a, _ in train]); mean = A.mean(0); std = A.std(0) + 1e-6
    # state-only: current state -> chunk; action-history: 10 actions -> chunk
    Xs, Ys = windows(train)
    state_x = Xs[:, -1, 16:]
    action_x = Xs[:, :, :16]
    results = {}
    for name, x, dim in [("state_only_mlp", state_x, 16), ("action_history_mlp", action_x, 16 * H)]:
        model = MLP(dim, C * 16, hidden=512, layers=3).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        if name == "state_only_mlp":
            xb_all = torch.from_numpy(((state_x - mean) / std).astype(np.float32))
        else:
            xb_all = torch.from_numpy(((action_x - mean) / std).reshape(len(action_x), -1).astype(np.float32))
        yb_all = torch.from_numpy(((Ys - mean) / std).astype(np.float32)).reshape(len(Ys), -1)
        steps = 0
        bs = 256
        while steps < args.steps:
            perm = torch.randperm(len(xb_all))[:bs]
            xb = xb_all[perm].to(device); yb = yb_all[perm].to(device)
            loss = F.mse_loss(model(xb), yb)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); steps += 1
        model.eval()
        def evaluate(eps):
            errs = []
            with torch.no_grad():
                for a, s in eps:
                    for i in range(0, len(a) - H - C + 1, 5):
                        if name == "state_only_mlp":
                            inp = torch.from_numpy(((s[i + H - 1][None] - mean) / std).astype(np.float32)).to(device)
                        else:
                            inp = torch.from_numpy(((a[i:i + H][None] - mean) / std).reshape(1, -1).astype(np.float32)).to(device)
                        pred = model(inp).view(1, C, 16)[0].cpu().numpy() * std + mean
                        errs.append(np.abs(pred - a[i + H:i + H + C]))
            e = np.stack(errs)
            return {"samples": int(len(e)), "mae": float(e.mean()),
                    "mae_by_horizon": e.mean(axis=(0, 2)).round(5).tolist(),
                    "left_mae": float(e[:, :, :7].mean()), "right_mae": float(e[:, :, 8:15].mean())}
        results[name] = {"test": evaluate(test), "cross_session": evaluate(cross),
                         "params": sum(p.numel() for p in model.parameters()), "steps": steps}
        print(name, results[name]["test"]["mae"], results[name]["cross_session"]["mae"], flush=True)
    (args.out / "no_vision_controls.json").write_text(json.dumps({
        "protocol": "train 0826-200 ep 0-179; test 180-199; cross 0902 0-19",
        "note": "state-only uses the current command cache; action-history uses past actions; no images",
        "results": results}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
