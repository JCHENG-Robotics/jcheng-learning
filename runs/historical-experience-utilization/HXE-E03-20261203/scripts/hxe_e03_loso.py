#!/usr/bin/env python3
"""HXE-E03-B: leave-one-session-out product identity with frozen features."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CLASSES = ["BE WTR", "Coca-Cola", "Sprite"]
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_backbone(device):
    from torchvision.models import ResNet18_Weights, resnet18

    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Identity()
    model.eval().to(device)
    return model


@torch.no_grad()
def extract(images, model, device, batch=64):
    out = []
    for i in range(0, len(images), batch):
        x = torch.from_numpy(images[i:i + batch]).permute(0, 3, 1, 2).float() / 255.0
        x = (x - MEAN) / STD
        out.append(model(x.to(device)).cpu().numpy())
    return np.concatenate(out, axis=0)


def probe(Xtr, ytr, Xte):
    clf = make_pipeline(StandardScaler(),
                        LogisticRegression(class_weight="balanced", C=1.0, max_iter=2000))
    clf.fit(Xtr, ytr)
    return clf.predict(Xte)


def bootstrap(y_true, y_pred, groups, labels, n_boot=1000):
    y_true, y_pred, groups = np.asarray(y_true), np.asarray(y_pred), np.asarray(groups)
    uniq = np.unique(groups)
    rng = np.random.default_rng(0)
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([np.where(groups == g)[0] for g in pick])
        vals.append(f1_score(y_true[idx], y_pred[idx], average="macro", labels=labels, zero_division=0))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def report(y_true, y_pred, groups, labels, names):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    recalls = {}
    for i, name in zip(labels, names):
        denom = int(cm[labels.index(i)].sum())
        recalls[name] = float(cm[labels.index(i), labels.index(i)] / denom) if denom else 0.0
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "accuracy": float((np.asarray(y_true) == np.asarray(y_pred)).mean()),
        "per_class_recall": recalls,
        "confusion_matrix": cm.tolist(),
        "n": int(len(y_true)),
        "bootstrap_macro_f1_95ci": bootstrap(y_true, y_pred, groups, labels),
    }


def balanced_0902(z, per_class=42):
    labels, eps = z["label"], z["episode"]
    keep_eps = []
    for cls in range(3):
        e = sorted(set(int(x) for x in eps[labels == cls]))
        if len(e) > per_class:
            idx = np.linspace(0, len(e) - 1, per_class).round().astype(int)
            e = [e[i] for i in idx]
        keep_eps += e
    return np.isin(eps, keep_eps)


def split_0826(z):
    labels, eps = z["label"], z["episode"]
    train_eps, test_eps = [], []
    for cls in range(3):
        e = sorted(set(int(x) for x in eps[labels == cls]))
        test_eps += e[::4]
        train_eps += [x for x in e if x not in set(e[::4])]
    return np.isin(eps, train_eps), np.isin(eps, test_eps)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-0818", required=True, type=Path)
    ap.add_argument("--cache-0826", required=True, type=Path)
    ap.add_argument("--cache-0902", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    z = {
        "0818": np.load(args.cache_0818),
        "0826": np.load(args.cache_0826),
        "0902": np.load(args.cache_0902),
    }
    model = load_backbone(args.device)
    feats = {name: extract(data["wrist"], model, args.device) for name, data in z.items()}

    def stack(names, mask_fn=None):
        X, y, g = [], [], []
        for name in names:
            data = z[name]
            mask = np.ones(len(data["label"]), dtype=bool) if mask_fn is None else mask_fn(name, data)
            X.append(feats[name][mask])
            y.append(data["label"][mask])
            g.append(data["episode"][mask])
        return np.concatenate(X), np.concatenate(y), np.concatenate(g)

    results = {"protocol": "HXE-E03-B", "device": args.device, "folds": []}

    # fold 1: hold out 0826, train on 0902. 2x2 diagnostic:
    # train all vs balanced 0902, test all vs E02 holdout 0826.
    mask_0902_bal = balanced_0902(z["0902"])
    _, te82 = split_0826(z["0826"])
    combos = [
        ("0902 (all)", None, "0826 (all)", None, "primary"),
        ("0902 (balanced 42/class)", lambda name, data: mask_0902_bal, "0826 (all)", None, "diagnostic"),
        ("0902 (all)", None, "0826 (E02 holdout)", lambda name, data: te82, "diagnostic"),
        ("0902 (balanced 42/class)", lambda name, data: mask_0902_bal, "0826 (E02 holdout)", lambda name, data: te82, "diagnostic"),
    ]
    for train_label, train_mask_fn, test_label, test_mask_fn, variant in combos:
        Xtr, ytr, _ = stack(["0902"], train_mask_fn)
        Xte, yte, gte = stack(["0826"], test_mask_fn)
        pred = probe(Xtr, ytr, Xte)
        results["folds"].append({
            "held_out": "0826", "train": train_label, "test": test_label,
            "variant": variant, "classes": 3,
            "train_samples": int(len(ytr)), "test_samples": int(len(yte)),
            "train_episodes": int(len(set(z["0902"]["episode"]))),
            "test_episodes": int(len(set(gte))),
            **report(yte, pred, gte, [0, 1, 2], CLASSES),
        })

    # fold 2: hold out 0902, train on 0826 (E02 reference)
    Xtr, ytr, _ = stack(["0826"])
    mask_0902 = balanced_0902(z["0902"])
    Xte, yte, gte = stack(["0902"], lambda name, data: mask_0902)
    pred = probe(Xtr, ytr, Xte)
    results["folds"].append({
        "held_out": "0902", "train": "0826", "classes": 3, "variant": "primary",
        "train_samples": int(len(ytr)), "test_samples": int(len(yte)),
        "train_episodes": int(len(set(z["0826"]["episode"]))),
        "test_episodes": int(len(set(gte))),
        **report(yte, pred, gte, [0, 1, 2], CLASSES),
    })

    # diagnostic: hold out 0818 (2-class Coca-Cola/Sprite).
    # 0818 has no BE WTR, and its wrist view can be occluded by a foreground
    # Sprite (ep2: Coca-Cola label, Sprite in front). Not part of the 3-class claim.
    Xtr, ytr, _ = stack(["0826", "0902"], lambda name, data: data["label"] > 0)
    Xte, yte, gte = stack(["0818"], lambda name, data: data["label"] > 0)
    pred = probe(Xtr, ytr, Xte)
    results["folds"].append({
        "held_out": "0818", "train": "0826+0902", "classes": 2,
        "diagnostic": True,
        "excluded_reason": "0818 has no BE WTR; the active wrist view can be occluded by a foreground Sprite (ep2: Coca-Cola label, Sprite in front)",
        "class_names": ["Coca-Cola", "Sprite"],
        "train_samples": int(len(ytr)), "test_samples": int(len(yte)),
        "train_episodes": int(len(set(z["0826"]["episode"])) + len(set(z["0902"]["episode"]))),
        "test_episodes": int(len(set(gte))),
        **report(yte, pred, gte, [1, 2], ["Coca-Cola", "Sprite"]),
    })

    three = [f for f in results["folds"] if f["classes"] == 3 and f.get("variant") == "primary"]
    results["verdict"] = {
        "loso_3class_min_macro_f1": float(min(f["macro_f1"] for f in three)),
        "loso_3class_all_above_0_70": bool(all(f["macro_f1"] >= 0.70 for f in three)),
        "note": "two primary 3-class folds (0826 held out, 0902 held out); the 2x2 0826 diagnostic and the 0818 2-class fold are separate",
    }
    (args.out / "loso.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results["verdict"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
