#!/usr/bin/env python3
"""HXE-E04-C: evaluate label-free crops on the reverse identity gap."""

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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--identity-0818", required=True, type=Path)
    ap.add_argument("--identity-0826", required=True, type=Path)
    ap.add_argument("--identity-0902", required=True, type=Path)
    ap.add_argument("--crop-0818", required=True, type=Path)
    ap.add_argument("--crop-0826", required=True, type=Path)
    ap.add_argument("--crop-0902", required=True, type=Path)
    ap.add_argument("--visibility", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--draws", type=int, default=20)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    ident = {"0818": np.load(args.identity_0818), "0826": np.load(args.identity_0826),
             "0902": np.load(args.identity_0902)}
    crops = {"0818": np.load(args.crop_0818), "0826": np.load(args.crop_0826),
             "0902": np.load(args.crop_0902)}
    views = {
        "original": {s: ident[s]["wrist"] for s in ident},
        "colour": {s: crops[s]["wrist_colour"] for s in crops},
        "centre": {s: crops[s]["wrist_centre"] for s in crops},
    }
    model = load_backbone(args.device)
    feats = {v: {s: extract(views[v][s], model, args.device) for s in views[v]} for v in views}

    vis = json.loads(args.visibility.read_text())
    flagged = {(r["session"], int(r["episode"])) for r in vis["episodes"] if r.get("flagged")}
    keep_0818 = np.array([("0818", int(e)) not in flagged for e in ident["0818"]["episode"]])

    mask_0902_bal = balanced_0902(ident["0902"])
    tr82, te82 = split_0826(ident["0826"])
    all_0826 = np.ones(len(ident["0826"]["label"]), dtype=bool)

    results = {"protocol": "HXE-E04-C", "device": args.device, "conditions": [], "few_shot": {},
               "crop_coverage": {
                   s: {
                       "colour_rate": float(np.mean(crops[s]["crop_ok"])),
                       "centre_fallback_rate": float(1 - np.mean(crops[s]["crop_ok"])),
                   } for s in crops}}

    def run(name, view, train_sets, test_set, test_mask):
        Xtr = np.concatenate([feats[view][s][m] for s, m in train_sets])
        ytr = np.concatenate([ident[s]["label"][m] for s, m in train_sets])
        Xte = feats[view][test_set][test_mask]
        yte = ident[test_set]["label"][test_mask]
        gte = ident[test_set]["episode"][test_mask]
        pred = probe(Xtr, ytr, Xte)
        results["conditions"].append({
            "name": name, "view": view, "test": test_set,
            "train_samples": int(len(ytr)), "test_samples": int(len(yte)),
            **report(yte, pred, gte),
        })

    for view in views:
        run(f"reverse_balanced[{view}]", view, [("0902", mask_0902_bal)], "0826", all_0826)
        run(f"reverse_balanced+0818[{view}]", view,
            [("0902", mask_0902_bal), ("0818", keep_0818)], "0826", all_0826)
        run(f"forward_0826->0902[{view}]", view,
            [("0826", np.ones(len(ident["0826"]["label"]), dtype=bool))], "0902", mask_0902_bal)

    # few-shot: 0902 balanced + k 0826 episodes -> 0826 E02 holdout, per view
    for view in views:
        results["few_shot"][view] = {}
        for k in (1, 5):
            runs = []
            for draw in range(args.draws):
                rng = np.random.default_rng(draw)
                sel = []
                for cls in range(3):
                    pool = sorted(set(int(e) for e in ident["0826"]["episode"][tr82 & (ident["0826"]["label"] == cls)]))
                    sel += rng.choice(pool, size=min(k, len(pool)), replace=False).tolist()
                m82 = np.isin(ident["0826"]["episode"], sel)
                Xtr = np.concatenate([feats[view]["0902"][mask_0902_bal], feats[view]["0826"][m82]])
                ytr = np.concatenate([ident["0902"]["label"][mask_0902_bal], ident["0826"]["label"][m82]])
                Xte = feats[view]["0826"][te82]
                yte = ident["0826"]["label"][te82]
                gte = ident["0826"]["episode"][te82]
                pred = probe(Xtr, ytr, Xte)
                runs.append(report(yte, pred, gte))
            results["few_shot"][view][f"k{k}"] = {
                "draws": args.draws,
                "macro_f1_mean": float(np.mean([r["macro_f1"] for r in runs])),
                "macro_f1_std": float(np.std([r["macro_f1"] for r in runs], ddof=1)),
                "per_class_recall_mean": {
                    name: float(np.mean([r["per_class_recall"][name] for r in runs]))
                    for name in CLASSES
                },
            }

    (args.out / "crop_eval.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps({"conditions": [(c["name"], round(c["macro_f1"], 3)) for c in results["conditions"]],
                      "few_shot": {v: {k: round(x["macro_f1_mean"], 3) for k, x in d.items()}
                                   for v, d in results["few_shot"].items()}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
