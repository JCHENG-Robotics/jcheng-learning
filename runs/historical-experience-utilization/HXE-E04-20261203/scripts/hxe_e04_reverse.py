#!/usr/bin/env python3
"""HXE-E04-B: can the reverse (0902 -> 0826) identity gap be calibrated?

Conditions:
  - 0902 all / balanced 42-per-class
  - 0902 balanced + target-visible 0818 episodes (colour audit)
  - 0902 balanced + k 0826 calibration episodes per class (k=1/5/10)
  - few-shot only (k 0826 episodes, no 0902)
Test: 0826 all episodes, or the E02 34-episode holdout for the few-shot runs.
"""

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


def bootstrap(y_true, y_pred, groups, n_boot=1000):
    y_true, y_pred, groups = np.asarray(y_true), np.asarray(y_pred), np.asarray(groups)
    uniq = np.unique(groups)
    rng = np.random.default_rng(0)
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([np.where(groups == g)[0] for g in pick])
        vals.append(f1_score(y_true[idx], y_pred[idx], average="macro", zero_division=0))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def report(y_true, y_pred, groups):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "accuracy": float((np.asarray(y_true) == np.asarray(y_pred)).mean()),
        "per_class_recall": {
            name: float(cm[i, i] / cm[i].sum()) if cm[i].sum() else 0.0
            for i, name in enumerate(CLASSES)
        },
        "confusion_matrix": cm.tolist(),
        "n": int(len(y_true)),
        "bootstrap_macro_f1_95ci": bootstrap(y_true, y_pred, groups),
    }


def balanced_0902(z, per_class=42):
    labels, eps = z["label"], z["episode"]
    keep = []
    for cls in range(3):
        e = sorted(set(int(x) for x in eps[labels == cls]))
        if len(e) > per_class:
            idx = np.linspace(0, len(e) - 1, per_class).round().astype(int)
            e = [e[i] for i in idx]
        keep += e
    return np.isin(eps, keep)


def split_0826(z):
    labels, eps = z["label"], z["episode"]
    train, test = [], []
    for cls in range(3):
        e = sorted(set(int(x) for x in eps[labels == cls]))
        test += e[::4]
        train += [x for x in e if x not in set(e[::4])]
    return np.isin(eps, train), np.isin(eps, test)


def centroids(feats, labels):
    out = {}
    for cls in range(3):
        x = feats[labels == cls]
        x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
        out[cls] = x.mean(axis=0) / max(np.linalg.norm(x.mean(axis=0)), 1e-9)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-0818", required=True, type=Path)
    ap.add_argument("--cache-0826", required=True, type=Path)
    ap.add_argument("--cache-0902", required=True, type=Path)
    ap.add_argument("--visibility", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--draws", type=int, default=20)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    z = {"0818": np.load(args.cache_0818), "0826": np.load(args.cache_0826), "0902": np.load(args.cache_0902)}
    model = load_backbone(args.device)
    feats = {k: extract(v["wrist"], model, args.device) for k, v in z.items()}

    # target-visible 0818: drop colour-audit flagged episodes
    vis = json.loads(args.visibility.read_text())
    flagged = {(r["session"], int(r["episode"])) for r in vis["episodes"] if r.get("flagged")}
    keep_0818 = np.array([("0818", int(e)) not in flagged for e in z["0818"]["episode"]])

    mask_0902_bal = balanced_0902(z["0902"])
    tr82, te82 = split_0826(z["0826"])
    results = {"protocol": "HXE-E04-B", "device": args.device, "conditions": [],
               "few_shot": {}, "centroids": {}}

    # feature-space diagnosis: cosine similarity between session centroids
    c82 = centroids(feats["0826"], z["0826"]["label"])
    c90 = centroids(feats["0902"], z["0902"]["label"])
    sim = {}
    for i, ni in enumerate(CLASSES):
        for j, nj in enumerate(CLASSES):
            sim[f"0826/{ni} vs 0902/{nj}"] = float(np.dot(c82[i], c90[j]))
    results["centroids"] = sim

    def run(name, train_mask, test_mask, train_key="0902", test_key="0826"):
        Xtr = feats[train_key][train_mask]
        ytr = z[train_key]["label"][train_mask]
        Xte = feats[test_key][test_mask]
        yte = z[test_key]["label"][test_mask]
        gte = z[test_key]["episode"][test_mask]
        pred = probe(Xtr, ytr, Xte)
        results["conditions"].append({"name": name, "train": train_key, "test": test_key,
                                      "train_samples": int(train_mask.sum()),
                                      "test_samples": int(test_mask.sum()),
                                      **report(yte, pred, gte)})

    all_0826 = np.ones(len(z["0826"]["label"]), dtype=bool)
    run("0902_all -> 0826_all", np.ones(len(z["0902"]["label"]), dtype=bool), all_0826)
    run("0902_balanced -> 0826_all", mask_0902_bal, all_0826)
    run("0902_balanced + 0818_visible -> 0826_all", mask_0902_bal, all_0826)  # placeholder, replaced below
    # combined training set: 0902 balanced + visible 0818
    Xtr = np.concatenate([feats["0902"][mask_0902_bal], feats["0818"][keep_0818]])
    ytr = np.concatenate([z["0902"]["label"][mask_0902_bal], z["0818"]["label"][keep_0818]])
    Xte = feats["0826"][all_0826]
    yte = z["0826"]["label"][all_0826]
    gte = z["0826"]["episode"][all_0826]
    pred = probe(Xtr, ytr, Xte)
    results["conditions"][-1] = {"name": "0902_balanced + 0818_visible -> 0826_all",
                                 "train": "0902+0818", "test": "0826",
                                 "train_samples": int(len(ytr)), "test_samples": int(len(yte)),
                                 **report(yte, pred, gte)}

    # few-shot: 0902 balanced + k 0826 calibration episodes, test on 0826 E02 holdout
    pool = sorted(set(int(e) for e in z["0826"]["episode"][tr82]))
    test_eps = sorted(set(int(e) for e in z["0826"]["episode"][te82]))
    for mode in ("with_0902", "only_0826"):
        results["few_shot"][mode] = {}
        for k in (1, 5, 10):
            runs = []
            for draw in range(args.draws):
                rng = np.random.default_rng(draw)
                sel = []
                for cls in range(3):
                    pool_cls = sorted(set(int(e) for e in z["0826"]["episode"][tr82 & (z["0826"]["label"] == cls)]))
                    sel += rng.choice(pool_cls, size=min(k, len(pool_cls)), replace=False).tolist()
                m82 = np.isin(z["0826"]["episode"], sel)
                if mode == "with_0902":
                    Xtr = np.concatenate([feats["0902"][mask_0902_bal], feats["0826"][m82]])
                    ytr = np.concatenate([z["0902"]["label"][mask_0902_bal], z["0826"]["label"][m82]])
                else:
                    Xtr, ytr = feats["0826"][m82], z["0826"]["label"][m82]
                Xte = feats["0826"][te82]
                yte = z["0826"]["label"][te82]
                gte = z["0826"]["episode"][te82]
                pred = probe(Xtr, ytr, Xte)
                runs.append(report(yte, pred, gte))
            results["few_shot"][mode][f"k{k}"] = {
                "draws": args.draws,
                "macro_f1_mean": float(np.mean([r["macro_f1"] for r in runs])),
                "macro_f1_std": float(np.std([r["macro_f1"] for r in runs], ddof=1)),
                "per_class_recall_mean": {
                    name: float(np.mean([r["per_class_recall"][name] for r in runs]))
                    for name in CLASSES
                },
            }

    (args.out / "reverse.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps({"conditions": [(c["name"], round(c["macro_f1"], 3)) for c in results["conditions"]],
                      "few_shot": {m: {k: round(v["macro_f1_mean"], 3) for k, v in d.items()}
                                   for m, d in results["few_shot"].items()}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
