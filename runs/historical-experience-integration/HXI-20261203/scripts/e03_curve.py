#!/usr/bin/env python3
"""Parse the ACT training log into a convergence curve (no model loading)."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--figdir", required=True, type=Path)
    args = ap.parse_args()
    text = args.log.read_text(errors="ignore").replace("\r", "\n")
    train, evals = [], []
    for m in re.finditer(r"step:(\d+) .*?loss:([0-9.]+)", text):
        train.append((int(m.group(1)), float(m.group(2))))
    for m in re.finditer(r"step (\d+): eval_loss=([0-9.]+)", text):
        evals.append((int(m.group(1)), float(m.group(2))))
    args.out.mkdir(parents=True, exist_ok=True)
    args.figdir.mkdir(parents=True, exist_ok=True)
    (args.out / "act_training_curve.json").write_text(json.dumps({
        "train": [{"step": s, "loss": v} for s, v in train],
        "eval": [{"step": s, "loss": v} for s, v in evals],
        "last_train_step": train[-1][0] if train else None,
    }, indent=2) + "\n")
    fig, ax = plt.subplots(figsize=(9, 4.2))
    if train:
        ax.plot([s for s, _ in train], [v for _, v in train], lw=1, label="train loss")
    if evals:
        ax.plot([s for s, _ in evals], [v for _, v in evals], "o-", lw=1.4, label="eval loss")
    ax.set_xlabel("step"); ax.set_ylabel("loss")
    ax.set_title("ACT full-session training curve")
    ax.legend(); ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(args.figdir / "act_training.png"); plt.close(fig)
    print(json.dumps({"train_points": len(train), "eval_points": len(evals),
                      "last": train[-1] if train else None, "evals": evals}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
