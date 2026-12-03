#!/usr/bin/env python3
"""Render HXE-E03 figures from data/loso.json and data/action.json."""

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
    loso = json.loads((here / "data/loso.json").read_text())
    action = json.loads((here / "data/action.json").read_text())
    out = here / "figures"
    out.mkdir(exist_ok=True)

    # 1. LOSO bars
    rows = []
    for f in loso["folds"]:
        if f["classes"] == 3 and f["held_out"] == "0826":
            rows.append((f"0826 test ← {f['train']}\n{f.get('test', '')}", f["macro_f1"], "primary" if f.get("variant") == "primary" else "diagnostic"))
        elif f["classes"] == 3:
            rows.append((f"0902 test ← 0826 train", f["macro_f1"], "primary"))
        elif f["classes"] == 2:
            rows.append(("0818 test ← 0826+0902\n(2-class diagnostic)", f["macro_f1"], "diagnostic"))
    fig, ax = plt.subplots(figsize=(9, 4.6))
    labels = [r[0] for r in rows]
    vals = [r[1] for r in rows]
    colors = ["#1f77b4" if r[2] == "primary" else "#b0b0b0" for r in rows]
    y = np.arange(len(rows))[::-1]
    ax.barh(y, vals, color=colors, height=0.6)
    ax.axvline(0.70, color="black", linestyle="--", linewidth=1, label="0.70 gate")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("macro-F1")
    ax.set_title("HXE-E03-B: session-held-out product identity")
    for yi, val in zip(y, vals):
        ax.text(val + 0.01, yi, f"{val:.3f}", va="center", fontsize=8)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "e03_loso.png", dpi=160)
    plt.close(fig)

    # 2. LOSO confusion matrices
    names = [
        ("0826", "0826 held out\n(train 0902 all)"),
        ("0902", "0902 held out\n(train 0826 all)"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, (held, title) in zip(axes, names):
        f = next(x for x in loso["folds"] if x["held_out"] == held and x["classes"] == 3 and x.get("variant", "primary") == "primary")
        cm = np.array(f["confusion_matrix"], dtype=float)
        cmn = cm / cm.sum(axis=1, keepdims=True)
        im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(3)); ax.set_yticks(range(3))
        ax.set_xticklabels(CLASSES, rotation=30, ha="right", fontsize=8)
        ax.set_yticklabels(CLASSES, fontsize=8)
        ax.set_title(f"{title}\nF1 {f['macro_f1']:.3f}", fontsize=9)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center",
                        color="white" if cmn[i, j] > 0.5 else "black", fontsize=8)
    fig.colorbar(im, ax=axes, fraction=0.03, pad=0.02)
    fig.suptitle("HXE-E03-B cross-session confusion (row-normalised)", fontsize=10)
    fig.savefig(out / "e03_loso_confusion.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 3. action MLP
    conds = ["state", "history", "wrist_state", "wrist_state_history",
             "front_state", "shuffled_wrist_state"]
    labels = ["state", "history", "wrist+state", "wrist+state+hist", "front+state", "shuffled wrist+state"]
    full = [np.mean([r["mae_h8"] for r in action["conditions"][c]]) for c in conds]
    amb = [action["ambiguous_primary"]["conditions"][c]["mae_h8"] for c in conds]
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(conds)); w = 0.38
    ax.bar(x - w / 2, full, w, label="full 0902 test", color="#1f77b4")
    ax.bar(x + w / 2, amb, w, label="state-ambiguous subset", color="#ff7f0e")
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("MAE h8 (rad)")
    ax.set_title("HXE-E03-A: action prediction, MLP (lower is better)")
    for i, (f_, a_) in enumerate(zip(full, amb)):
        ax.text(i - w / 2, f_ + 0.004, f"{f_:.3f}", ha="center", fontsize=7)
        ax.text(i + w / 2, a_ + 0.004, f"{a_:.3f}", ha="center", fontsize=7)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "e03_action_mlp.png", dpi=160)
    plt.close(fig)

    # 4. action linear controls
    lconds = ["state", "history", "wrist_state", "wrist_state_history", "front_state"]
    llabels = ["state", "history", "wrist+state", "wrist+state+hist", "front+state"]
    lfull = [action["linear_controls"][c]["full"]["mae_h8"] for c in lconds]
    lamb = [action["linear_controls"][c]["ambiguous"]["mae_h8"] for c in lconds]
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(lconds)); w = 0.38
    ax.bar(x - w / 2, lfull, w, label="full 0902 test", color="#1f77b4")
    ax.bar(x + w / 2, lamb, w, label="state-ambiguous subset", color="#ff7f0e")
    ax.set_xticks(x); ax.set_xticklabels(llabels, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("MAE h8 (rad)")
    ax.set_title("HXE-E03-A: action prediction, Ridge control (lower is better)")
    for i, (f_, a_) in enumerate(zip(lfull, lamb)):
        ax.text(i - w / 2, f_ + 0.002, f"{f_:.3f}", ha="center", fontsize=7)
        ax.text(i + w / 2, a_ + 0.002, f"{a_:.3f}", ha="center", fontsize=7)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "e03_action_linear.png", dpi=160)
    plt.close(fig)
    print("figures written to", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
