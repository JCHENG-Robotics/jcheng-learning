#!/usr/bin/env python3
"""Figures for HXE Task A."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    d = json.loads(args.data.read_text())
    p = d["sources"]["piper_x"]; k = d["sources"]["jcr_mmr_002_0826"]
    labels = ["PiPER X", "JCR_MMR_002 0826"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    axes[0].bar(labels, [p["audit"]["episodes"]["count"], k["audit"]["episodes"]["count"]], color=["#5fa06a", "#5f8fd9"])
    axes[0].set_title("Episodes")
    axes[1].bar(labels, [p["segments"]["per_episode"], k["segments"]["per_episode"]], color=["#5fa06a", "#5f8fd9"])
    axes[1].set_title("Segments per episode")
    axes[2].bar(labels, [p["normalized_motion"]["velocity_norm_p95"], k["normalized_motion"]["velocity_norm_p95"]], color=["#5fa06a", "#5f8fd9"])
    axes[2].set_title("Range-normalised speed p95")
    fig.tight_layout(); fig.savefig(args.out / "task_a_comparison.png"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for name, s, color in [("PiPER X", p, "#5fa06a"), ("JCR_MMR_002", k, "#5f8fd9")]:
        vals = sorted(s["primitives"]["candidates"], key=lambda x: -x["instances"])
        ax.plot(range(len(vals)), [v["instances"] for v in vals], "o-", label=name, color=color)
    ax.set_xlabel("candidate rank"); ax.set_ylabel("instances"); ax.set_title("Candidate primitive frequency")
    ax.legend(); ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(args.out / "task_a_primitives.png"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.bar(["PiPER X", "JCR_MMR_002"], [p["normalized_motion"]["path_norm_median"], k["normalized_motion"]["path_norm_median"]], color=["#5fa06a", "#5f8fd9"])
    ax.set_ylabel("normalised path length (range units)"); ax.set_title("Episode motion amount (dimensionless)")
    fig.tight_layout(); fig.savefig(args.out / "task_a_path.png"); plt.close(fig)
    print("figures written")
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
