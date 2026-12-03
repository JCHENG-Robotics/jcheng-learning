#!/usr/bin/env python3
"""Render HXE-E05 crop-grid figures."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> int:
    here = Path(__file__).resolve().parents[1]
    r = json.loads((here / "data/crop_grid.json").read_text())
    out = here / "figures"
    out.mkdir(exist_ok=True)

    crops = ["full", "centre70", "centre50", "bottom70", "bottom55", "top70"]
    labels = ["full", "centre\n70%", "centre\n50%", "bottom\n70%", "bottom\n55%", "top\n70%"]
    reverse = [r["crops"][f"reverse_balanced[{c}]"]["macro_f1"] for c in crops]
    forward = [r["crops"][f"forward_0826->0902[{c}]"]["macro_f1"] for c in crops]
    k1 = [r["few_shot"][c]["k1"]["macro_f1_mean"] for c in crops]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    x = np.arange(len(crops)); w = 0.38
    axes[0].bar(x - w / 2, reverse, w, label="reverse 0902->0826", color="#1f77b4")
    axes[0].bar(x + w / 2, forward, w, label="forward 0826->0902", color="#ff7f0e")
    axes[0].axhline(0.70, color="black", linestyle="--", linewidth=1)
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels, fontsize=8)
    axes[0].set_ylim(0, 1.05); axes[0].set_ylabel("macro-F1")
    axes[0].set_title("zero-shot identity by crop", fontsize=9)
    axes[0].legend(fontsize=8)
    for i, (a, b) in enumerate(zip(reverse, forward)):
        axes[0].text(i - w / 2, a + 0.01, f"{a:.3f}", ha="center", fontsize=7)
        axes[0].text(i + w / 2, b + 0.01, f"{b:.3f}", ha="center", fontsize=7)

    axes[1].bar(x - w / 2, k1, w, label="1-shot", color="#2ca02c")
    k5 = [r["few_shot"][c]["k5"]["macro_f1_mean"] for c in crops]
    axes[1].bar(x + w / 2, k5, w, label="5-shot", color="#9467bd")
    axes[1].set_xticks(x); axes[1].set_xticklabels(labels, fontsize=8)
    axes[1].set_ylim(0.9, 1.01); axes[1].set_ylabel("macro-F1 (0826 holdout)")
    axes[1].set_title("few-shot reverse calibration", fontsize=9)
    axes[1].legend(fontsize=8)
    for i, (a, b) in enumerate(zip(k1, k5)):
        axes[1].text(i - w / 2, a + 0.003, f"{a:.3f}", ha="center", fontsize=7)
        axes[1].text(i + w / 2, b + 0.003, f"{b:.3f}", ha="center", fontsize=7)

    fig.suptitle("HXE-E05: label-free crop grid (centre 50% wins)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "e05_crop_grid.png", dpi=160)
    plt.close(fig)
    print("figures written to", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
