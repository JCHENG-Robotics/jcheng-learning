#!/usr/bin/env python3
"""Render HXE-E07 detector-vs-centre50 figures."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CLASSES = ["BE WTR", "Coca-Cola", "Sprite"]


def main() -> int:
    here = Path(__file__).resolve().parents[1]
    ev = json.loads((here / "data/detector_eval.json").read_text())
    e05 = json.loads((here.parent / "HXE-E05-20261203" / "data/crop_grid.json").read_text())
    out = here / "figures"
    out.mkdir(exist_ok=True)

    def centre50_metrics(mode):
        key = "reverse_balanced[centre50]" if mode == "reverse" else "forward_0826->0902[centre50]"
        return e05["crops"][key]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, mode, title in [
        (axes[0], "forward", "forward 0826->0902 (0902 test)"),
        (axes[1], "reverse", "reverse 0902->0826 (0826 test)"),
    ]:
        det = ev[mode]["episode_level"]["per_class_recall"]
        base = centre50_metrics(mode)["per_class_recall"]
        x = np.arange(3); w = 0.36
        ax.bar(x - w / 2, [det[c] for c in CLASSES], w, label="pseudo-label detector", color="#d62728")
        ax.bar(x + w / 2, [base[c] for c in CLASSES], w, label="centre50 classifier", color="#2ca02c")
        ax.set_xticks(x); ax.set_xticklabels(CLASSES, fontsize=8)
        ax.set_ylim(0, 1.05); ax.set_ylabel("per-class recall")
        ax.set_title(title, fontsize=9)
        ax.legend(fontsize=8, loc="lower left")
        for i, c in enumerate(CLASSES):
            ax.text(i - w / 2, det[c] + 0.01, f"{det[c]:.2f}", ha="center", fontsize=7)
            ax.text(i + w / 2, base[c] + 0.01, f"{base[c]:.2f}", ha="center", fontsize=7)

    fig.suptitle("HXE-E07: 3-class detector vs centre50 identity (episode recall)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "e07_detector.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    labels = ["forward\nframe", "forward\nepisode", "reverse\nframe", "reverse\nepisode"]
    vals = [ev["forward"]["frame_level"]["macro_f1"], ev["forward"]["episode_level"]["macro_f1"],
            ev["reverse"]["frame_level"]["macro_f1"], ev["reverse"]["episode_level"]["macro_f1"]]
    ax.bar(labels, vals, color=["#d62728", "#d62728", "#d62728", "#d62728"])
    ax.axhline(0.8903, color="#2ca02c", linestyle="--", linewidth=1, label="centre50 forward 0.890")
    ax.axhline(0.9841, color="#1f77b4", linestyle="--", linewidth=1, label="centre50 reverse 0.984")
    ax.set_ylim(0, 1.05); ax.set_ylabel("macro-F1")
    ax.set_title("HXE-E07: detector identity macro-F1")
    ax.legend(fontsize=8)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "e07_detector_overall.png", dpi=160)
    plt.close(fig)
    print("figures written to", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
