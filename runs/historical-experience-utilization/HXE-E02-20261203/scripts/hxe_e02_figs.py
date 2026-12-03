#!/usr/bin/env python3
"""Render HXE-E02 figures from data/results.json."""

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
    results = json.loads((here / "data/results.json").read_text())
    out = here / "figures"
    out.mkdir(exist_ok=True)

    # 1. cross-session macro-F1
    wanted = [
        ("resnet18_front_linear_cross", "front\nfull frame"),
        ("resnet18_wrist_linear_cross", "wrist\nlinear"),
        ("resnet18_wrist_prototype_cross", "wrist\nprototype"),
    ]
    labels, vals, errs = [], [], []
    for name, label in wanted:
        row = next(c for c in results["conditions"] if c["name"] == name)
        labels.append(label)
        vals.append(row["macro_f1"])
        ci = row["bootstrap_macro_f1_95ci"]
        errs.append([row["macro_f1"] - ci[0], ci[1] - row["macro_f1"]])
    scratch = [c for c in results["conditions"]
               if c["name"] == "scratch_cnn_wrist_cross"]
    if scratch:
        labels.append("wrist\nscratch CNN")
        vals.append(float(np.mean([c["macro_f1"] for c in scratch])))
        errs.append([0.0, 0.0])
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(labels))
    colors = ["#b0b0b0", "#1f77b4", "#2ca02c", "#9467bd"][:len(labels)]
    ax.bar(x, vals, color=colors, width=0.6)
    ax.errorbar(x[:3], vals[:3], yerr=np.array(errs[:3]).T, fmt="none", ecolor="black", capsize=4)
    ax.axhline(1 / 6, color="black", linestyle="--", linewidth=1, label="balanced majority (0.167)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("cross-session macro-F1")
    ax.set_title("HXE-E02: 0826 -> 0902 product identity")
    ax.legend(loc="upper left", fontsize=8)
    for i, value in enumerate(vals):
        ax.text(i, value + 0.02, f"{value:.3f}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "e02_cross_session.png", dpi=160)
    plt.close(fig)

    # 2. few-shot
    fig, ax = plt.subplots(figsize=(6, 4))
    for kind, color, marker in (("wrist", "#1f77b4", "o"), ("prototype", "#2ca02c", "s")):
        ks = sorted(results["few_shot"].get(kind, {}))
        xs = [int(k[1:]) for k in ks]
        means = [results["few_shot"][kind][k]["macro_f1_mean"] for k in ks]
        stds = [results["few_shot"][kind][k]["macro_f1_std"] for k in ks]
        ax.errorbar(xs, means, yerr=stds, marker=marker, color=color, capsize=4,
                    label=f"{kind} + logistic" if kind == "wrist" else f"{kind}")
        for x_, y_ in zip(xs, means):
            ax.text(x_, y_ + 0.012, f"{y_:.3f}", ha="center", fontsize=8)
    ax.set_xticks([1, 5, 10])
    ax.set_xlabel("calibration episodes per class (0902)")
    ax.set_ylabel("held-out 0902 macro-F1")
    ax.set_ylim(0.8, 1.0)
    ax.set_title("HXE-E02: few-shot calibration on the new session")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "e02_few_shot.png", dpi=160)
    plt.close(fig)

    # 3. confusion matrices
    names = [
        ("resnet18_front_linear_cross", "front full frame"),
        ("resnet18_wrist_linear_cross", "wrist + linear"),
        ("resnet18_wrist_prototype_cross", "wrist + prototype"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, (name, title) in zip(axes, names):
        row = next(c for c in results["conditions"] if c["name"] == name)
        cm = np.array(row["confusion_matrix"], dtype=float)
        cmn = cm / cm.sum(axis=1, keepdims=True)
        im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(3)); ax.set_yticks(range(3))
        ax.set_xticklabels(CLASSES, rotation=30, ha="right", fontsize=8)
        ax.set_yticklabels(CLASSES, fontsize=8)
        ax.set_title(f"{title}\nF1 {row['macro_f1']:.3f}", fontsize=9)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center",
                        color="white" if cmn[i, j] > 0.5 else "black", fontsize=8)
    fig.colorbar(im, ax=axes, fraction=0.03, pad=0.02)
    fig.suptitle("HXE-E02 cross-session confusion (row-normalised)", fontsize=10)
    fig.savefig(out / "e02_confusion.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("figures written to", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
