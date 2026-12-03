#!/usr/bin/env python3
"""Render HXE-E04 figures from data/visibility.json and data/reverse.json."""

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
    vis = json.loads((here / "data/visibility.json").read_text())
    rev = json.loads((here / "data/reverse.json").read_text())
    out = here / "figures"
    out.mkdir(exist_ok=True)

    # 1. visibility summary
    sessions = ["0818", "0826", "0902"]
    classes = ["Coca-Cola", "Sprite"]
    flagged = [[vis["summary"][f"{s}/{c}"]["flagged"] / max(vis["summary"][f"{s}/{c}"]["episodes"], 1)
                for c in classes] for s in sessions]
    wrong = [[vis["summary"][f"{s}/{c}"]["mean_wrong_dominant_frac"] for c in classes] for s in sessions]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    x = np.arange(len(sessions)); w = 0.36
    for j, c in enumerate(classes):
        axes[0].bar(x + (j - 0.5) * w, [flagged[i][j] for i in range(len(sessions))], w,
                    label=c, color=["#d62728", "#2ca02c"][j])
        axes[1].bar(x + (j - 0.5) * w, [wrong[i][j] for i in range(len(sessions))], w,
                    label=c, color=["#d62728", "#2ca02c"][j])
    for ax, title, ylabel in [
        (axes[0], "colour-audit flagged episodes", "flagged fraction"),
        (axes[1], "wrong-colour dominance", "mean wrong-dominant fraction"),
    ]:
        ax.set_xticks(x); ax.set_xticklabels(sessions)
        ax.set_title(title, fontsize=9); ax.set_ylabel(ylabel)
        ax.legend(fontsize=8); ax.set_ylim(0, 1)
    fig.suptitle("HXE-E04-A: active-wrist target visibility (50-90% frames)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "e04_visibility.png", dpi=160)
    plt.close(fig)

    # 2. reverse zero-shot and few-shot
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    conds = ["0902_all -> 0826_all", "0902_balanced -> 0826_all",
             "0902_balanced + 0818_visible -> 0826_all"]
    labels = ["0902 all", "0902 balanced", "+ 0818 visible"]
    vals = [next(c for c in rev["conditions"] if c["name"] == n)["macro_f1"] for n in conds]
    cis = [next(c for c in rev["conditions"] if c["name"] == n)["bootstrap_macro_f1_95ci"] for n in conds]
    x = np.arange(len(vals))
    axes[0].bar(x, vals, color=["#b0b0b0", "#1f77b4", "#2ca02c"], width=0.6)
    axes[0].errorbar(x, vals, yerr=[[v - c[0] for v, c in zip(vals, cis)],
                                   [c[1] - v for v, c in zip(vals, cis)]],
                     fmt="none", ecolor="black", capsize=4)
    axes[0].axhline(0.70, color="black", linestyle="--", linewidth=1)
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels, fontsize=8)
    axes[0].set_ylim(0, 1); axes[0].set_ylabel("macro-F1")
    axes[0].set_title("reverse 0902 -> 0826 (all 0826)", fontsize=9)
    for i, v in enumerate(vals):
        axes[0].text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=8)

    for mode, color, marker in (("with_0902", "#1f77b4", "o"), ("only_0826", "#2ca02c", "s")):
        ks = sorted(rev["few_shot"][mode], key=lambda k: int(k[1:]))
        xs = [int(k[1:]) for k in ks]
        means = [rev["few_shot"][mode][k]["macro_f1_mean"] for k in ks]
        stds = [rev["few_shot"][mode][k]["macro_f1_std"] for k in ks]
        axes[1].errorbar(xs, means, yerr=stds, marker=marker, color=color, capsize=4,
                         label=("0902 balanced + k" if mode == "with_0902" else "k only"))
        for x_, y_ in zip(xs, means):
            axes[1].text(x_, y_ + 0.006, f"{y_:.3f}", ha="center", fontsize=8)
    axes[1].axhline(0.70, color="black", linestyle="--", linewidth=1)
    axes[1].set_xticks([1, 5, 10]); axes[1].set_xlabel("0826 episodes per class")
    axes[1].set_ylim(0.9, 1.01); axes[1].set_ylabel("0826 E02 holdout macro-F1")
    axes[1].set_title("reverse few-shot calibration", fontsize=9)
    axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)
    fig.suptitle("HXE-E04-B: can the reverse gap be calibrated?", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "e04_reverse.png", dpi=160)
    plt.close(fig)

    # 3. centroid similarity heatmap
    mat = np.zeros((3, 3))
    for i, ni in enumerate(CLASSES):
        for j, nj in enumerate(CLASSES):
            mat[i, j] = rev["centroids"][f"0826/{ni} vs 0902/{nj}"]
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(mat, cmap="Blues", vmin=0.80, vmax=0.95)
    ax.set_xticks(range(3)); ax.set_yticks(range(3))
    ax.set_xticklabels([f"0902 {c}" for c in CLASSES], rotation=25, ha="right", fontsize=8)
    ax.set_yticklabels([f"0826 {c}" for c in CLASSES], fontsize=8)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{mat[i, j]:.3f}", ha="center", va="center",
                    color="white" if mat[i, j] > 0.89 else "black", fontsize=9)
    ax.set_title("centroid cosine similarity\n(0826 rows vs 0902 columns)", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out / "e04_centroids.png", dpi=160)
    plt.close(fig)

    # 4. crop comparison
    crop = json.loads((here / "data/crop_eval.json").read_text())
    cond = {(c["name"], c["view"]): c["macro_f1"] for c in crop["conditions"]}
    few = crop["few_shot"]
    metrics = ["reverse\nbalanced", "forward\n0826->0902", "1-shot\n0826 holdout"]
    series = {
        "original": [cond[("reverse_balanced[original]", "original")],
                     cond[("forward_0826->0902[original]", "original")],
                     few["original"]["k1"]["macro_f1_mean"]],
        "colour-blob": [cond[("reverse_balanced[colour]", "colour")],
                        cond[("forward_0826->0902[colour]", "colour")],
                        few["colour"]["k1"]["macro_f1_mean"]],
        "centre 70%": [cond[("reverse_balanced[centre]", "centre")],
                       cond[("forward_0826->0902[centre]", "centre")],
                       few["centre"]["k1"]["macro_f1_mean"]],
    }
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(metrics)); w = 0.26
    colors = {"original": "#b0b0b0", "colour-blob": "#d62728", "centre 70%": "#2ca02c"}
    for j, (label, vals) in enumerate(series.items()):
        ax.bar(x + (j - 1) * w, vals, w, label=label, color=colors[label])
        for xi, v in zip(x + (j - 1) * w, vals):
            ax.text(xi, v + 0.01, f"{v:.3f}", ha="center", fontsize=7)
    ax.axhline(0.70, color="black", linestyle="--", linewidth=1)
    ax.set_xticks(x); ax.set_xticklabels(metrics, fontsize=8)
    ax.set_ylim(0, 1.05); ax.set_ylabel("macro-F1")
    ax.set_title("HXE-E04-C: label-free crops")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "e04_crops.png", dpi=160)
    plt.close(fig)
    print("figures written to", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
