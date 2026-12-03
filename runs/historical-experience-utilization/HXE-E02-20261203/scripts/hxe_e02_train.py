#!/usr/bin/env python3
"""HXE-E02: object-centric cross-session identity with frozen features.

Offline only. Reads the cache built by hxe_e02_cache.py; writes JSON results.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CLASSES = ["BE WTR", "Coca-Cola", "Sprite"]
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class SmallCNN(nn.Module):
    def __init__(self, out_dim=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.out = nn.Linear(128, out_dim)

    def forward(self, x):
        return self.out(self.net(x).flatten(1))


def metrics(y_true, y_pred, groups) -> dict:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    recalls = {}
    for i, name in enumerate(CLASSES):
        denom = int(cm[i].sum())
        recalls[name] = float(cm[i, i] / denom) if denom else 0.0
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "accuracy": float((np.asarray(y_true) == np.asarray(y_pred)).mean()),
        "per_class_recall": recalls,
        "confusion_matrix": cm.tolist(),
        "n": int(len(y_true)),
        "bootstrap_macro_f1_95ci": bootstrap_macro_f1(y_true, y_pred, groups),
    }


def bootstrap_macro_f1(y_true, y_pred, groups, n_boot=1000) -> list[float]:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    rng = np.random.default_rng(0)
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([np.where(groups == g)[0] for g in pick])
        vals.append(f1_score(y_true[idx], y_pred[idx], average="macro", zero_division=0))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def linear_probe(Xtr, ytr, Xte):
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", C=1.0, max_iter=2000),
    )
    clf.fit(Xtr, ytr)
    return clf.predict(Xte)


def prototype(Xtr, ytr, Xte):
    def unit(x):
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)

    Xtr, Xte = unit(Xtr), unit(Xte)
    means = np.stack([Xtr[ytr == c].mean(axis=0) for c in range(3)])
    means = unit(means)
    return (Xte @ means.T).argmax(axis=1)


def load_backbone(device):
    from torchvision.models import ResNet18_Weights, resnet18

    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Identity()
    model.eval().to(device)
    return model


@torch.no_grad()
def extract(images, model, device, batch=64) -> np.ndarray:
    out = []
    for i in range(0, len(images), batch):
        x = torch.from_numpy(images[i:i + batch]).permute(0, 3, 1, 2).float() / 255.0
        x = (x - MEAN) / STD
        out.append(model(x.to(device)).cpu().numpy())
    return np.concatenate(out, axis=0)


def train_scratch(images, y, seed=0, epochs=30, device="cuda", size=64):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    x = torch.from_numpy(images).permute(0, 3, 1, 2).float() / 255.0
    x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    y_t = torch.from_numpy(y).long()
    counts = np.bincount(y, minlength=3).astype(np.float32)
    weights = torch.tensor(len(y) / (3 * np.maximum(counts, 1)), dtype=torch.float32)
    model = SmallCNN().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss(weight=weights.to(device))
    for _ in range(epochs):
        model.train()
        idx = torch.randperm(len(y))
        for i0 in range(0, len(idx), 64):
            sel = idx[i0:i0 + 64]
            loss = loss_fn(model(x[sel].to(device)), y_t[sel].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    model.eval()
    return model


@torch.no_grad()
def predict_scratch(model, images, device, size=64):
    x = torch.from_numpy(images).permute(0, 3, 1, 2).float() / 255.0
    x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    return model(x.to(device)).argmax(1).cpu().numpy()


def split_0826(z):
    labels, eps = z["label"], z["episode"]
    train_eps, test_eps = [], []
    for cls in range(3):
        e = sorted(set(int(x) for x in eps[labels == cls]))
        test_eps += e[::4]
        train_eps += [x for x in e if x not in set(e[::4])]
    tr = np.isin(eps, train_eps)
    te = np.isin(eps, test_eps)
    return tr, te, sorted(train_eps), sorted(test_eps)


def split_0902(z):
    labels, eps = z["label"], z["episode"]
    cal_eps, test_eps = [], []
    for cls in range(3):
        e = sorted(set(int(x) for x in eps[labels == cls]))
        if len(e) > 42:
            keep = np.linspace(0, len(e) - 1, 42).round().astype(int)
            e = [e[i] for i in keep]
        cal_eps += e[::2]
        test_eps += e[1::2]
    cal = np.isin(eps, cal_eps)
    te = np.isin(eps, test_eps)
    return cal, te, sorted(cal_eps), sorted(test_eps)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--draws", type=int, default=20)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    z0826 = np.load(args.cache_dir / "0826.npz")
    z0902 = np.load(args.cache_dir / "0902.npz")
    tr, te, tr_eps, te_eps = split_0826(z0826)
    cal, ct, cal_eps, ct_eps = split_0902(z0902)

    results = {
        "protocol": "HXE-E02",
        "device": args.device,
        "splits": {
            "0826_train": {"episodes": len(tr_eps), "samples": int(tr.sum())},
            "0826_test": {"episodes": len(te_eps), "samples": int(te.sum())},
            "0902_cal": {"episodes": len(cal_eps), "samples": int(cal.sum())},
            "0902_test": {"episodes": len(ct_eps), "samples": int(ct.sum())},
            "class_counts": {
                "0826_train": np.bincount(z0826["label"][tr], minlength=3).tolist(),
                "0826_test": np.bincount(z0826["label"][te], minlength=3).tolist(),
                "0902_cal": np.bincount(z0902["label"][cal], minlength=3).tolist(),
                "0902_test": np.bincount(z0902["label"][ct], minlength=3).tolist(),
            },
        },
        "conditions": [],
        "few_shot": {},
    }

    model = load_backbone(args.device)
    feats = {}
    for tag, z in (("0826", z0826), ("0902", z0902)):
        feats[tag] = {
            "wrist": extract(z["wrist"], model, args.device),
            "front": extract(z["front"], model, args.device),
        }
        feats[tag]["wrist_front"] = np.concatenate([feats[tag]["wrist"], feats[tag]["front"]], axis=1)
    np.savez(args.out / "features.npz",
             **{f"{tag}_{kind}": value for tag in feats for kind, value in feats[tag].items()})

    def run(name, kind, train_mask, train_z, test_mask, test_z, test_split):
        Xtr = feats["0826" if train_z is z0826 else "0902"][kind][train_mask]
        ytr = z0826["label"][train_mask] if train_z is z0826 else z0902["label"][train_mask]
        Xte = feats["0826" if test_z is z0826 else "0902"][kind][test_mask]
        yte = z0826["label"][test_mask] if test_z is z0826 else z0902["label"][test_mask]
        gte = z0826["episode"][test_mask] if test_z is z0826 else z0902["episode"][test_mask]
        pred = linear_probe(Xtr, ytr, Xte)
        results["conditions"].append({
            "name": name, "kind": kind, "train": "0826" if train_z is z0826 else "0902",
            "test": test_split, "classifier": "logistic_regression",
            **metrics(yte, pred, gte),
        })

    # in-session 0826: wrist vs front
    run("resnet18_wrist_linear_insession", "wrist", tr, z0826, te, z0826, "0826_holdout")
    run("resnet18_front_linear_insession", "front", tr, z0826, te, z0826, "0826_holdout")
    # cross-session 0826 -> 0902: wrist, front, combined
    run("resnet18_wrist_linear_cross", "wrist", tr, z0826, ct, z0902, "0902_holdout")
    run("resnet18_front_linear_cross", "front", tr, z0826, ct, z0902, "0902_holdout")
    run("resnet18_wrist_front_linear_cross", "wrist_front", tr, z0826, ct, z0902, "0902_holdout")

    # prototype on the same split
    for tag, kind, train_mask, train_z, test_mask, test_z, split in [
        ("insession", "wrist", tr, z0826, te, z0826, "0826_holdout"),
        ("cross", "wrist", tr, z0826, ct, z0902, "0902_holdout"),
    ]:
        Xtr = feats["0826"][kind][train_mask]
        ytr = z0826["label"][train_mask]
        Xte = feats["0826" if test_z is z0826 else "0902"][kind][test_mask]
        yte = z0826["label"][test_mask] if test_z is z0826 else z0902["label"][test_mask]
        gte = z0826["episode"][test_mask] if test_z is z0826 else z0902["episode"][test_mask]
        pred = prototype(Xtr, ytr, Xte)
        results["conditions"].append({
            "name": f"resnet18_wrist_prototype_{tag}", "kind": kind,
            "train": "0826", "test": split, "classifier": "prototype",
            **metrics(yte, pred, gte),
        })

    # scratch CNN wrist, in-session and cross-session
    for seed in (0, 1, 2):
        model_s = train_scratch(z0826["wrist"][tr], z0826["label"][tr], seed=seed, device=args.device)
        for tag, test_mask, test_z, split in [
            ("insession", te, z0826, "0826_holdout"),
            ("cross", ct, z0902, "0902_holdout"),
        ]:
            images = z0826["wrist"][test_mask] if test_z is z0826 else z0902["wrist"][test_mask]
            yte = z0826["label"][test_mask] if test_z is z0826 else z0902["label"][test_mask]
            gte = z0826["episode"][test_mask] if test_z is z0826 else z0902["episode"][test_mask]
            pred = predict_scratch(model_s, images, args.device)
            results["conditions"].append({
                "name": f"scratch_cnn_wrist_{tag}", "kind": "wrist", "train": "0826",
                "test": split, "classifier": "scratch_cnn", "seed": seed,
                **metrics(yte, pred, gte),
            })

    # few-shot calibration on 0902 calibration episodes, test on held-out 0902 episodes
    for kind in ("wrist", "prototype"):
        results["few_shot"][kind] = {}
        for k in (1, 5, 10):
            runs = []
            for draw in range(args.draws):
                rng = np.random.default_rng(draw)
                sel = []
                for cls in range(3):
                    pool = sorted(set(int(e) for e in z0902["episode"][cal][z0902["label"][cal] == cls]))
                    picked = rng.choice(pool, size=k, replace=False)
                    sel += picked.tolist()
                mask = np.isin(z0902["episode"], sel)
                Xtr = feats["0902"]["wrist"][mask]
                ytr = z0902["label"][mask]
                Xte = feats["0902"]["wrist"][ct]
                yte = z0902["label"][ct]
                gte = z0902["episode"][ct]
                pred = linear_probe(Xtr, ytr, Xte) if kind == "wrist" else prototype(Xtr, ytr, Xte)
                runs.append(metrics(yte, pred, gte))
            results["few_shot"][kind][f"k{k}"] = {
                "draws": args.draws,
                "macro_f1_mean": float(np.mean([r["macro_f1"] for r in runs])),
                "macro_f1_std": float(np.std([r["macro_f1"] for r in runs], ddof=1)),
                "accuracy_mean": float(np.mean([r["accuracy"] for r in runs])),
                "per_class_recall_mean": {
                    name: float(np.mean([r["per_class_recall"][name] for r in runs]))
                    for name in CLASSES
                },
                "macro_f1_min": float(np.min([r["macro_f1"] for r in runs])),
                "macro_f1_max": float(np.max([r["macro_f1"] for r in runs])),
            }

    # verdicts
    cross = [c for c in results["conditions"]
             if c["test"] == "0902_holdout" and c["classifier"] == "logistic_regression"]
    wrist = next((c for c in cross if c["kind"] == "wrist"), None)
    front = next((c for c in cross if c["kind"] == "front"), None)
    verdict = {}
    if wrist:
        verdict["cross_session_transfer"] = bool(
            wrist["macro_f1"] >= 0.70 and min(wrist["per_class_recall"].values()) >= 0.60
        )
    if wrist and front:
        verdict["view_effect"] = {
            "wrist_macro_f1": wrist["macro_f1"],
            "front_macro_f1": front["macro_f1"],
            "delta": wrist["macro_f1"] - front["macro_f1"],
            "non_overlapping_ci": (
                wrist["bootstrap_macro_f1_95ci"][0] > front["bootstrap_macro_f1_95ci"][1]
            ),
        }
    k5 = results["few_shot"].get("wrist", {}).get("k5")
    verdict["few_shot_k5_closes_gap"] = bool(
        k5 and k5["macro_f1_mean"] >= 0.60 and min(k5["per_class_recall_mean"].values()) >= 0.50
    )
    results["verdict"] = verdict

    (args.out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(verdict, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
