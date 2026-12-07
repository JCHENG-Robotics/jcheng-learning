#!/usr/bin/env python3
"""HXE-E06: offline count/camera/class check for a captured JCR_MMR_002-style session.

Does not touch the robot, DDS or any device. Reads a LeRobot v3 root and prints
a JSON summary with errors and warnings.
"""

from __future__ import annotations

import argparse
import glob
import json
from collections import Counter
from pathlib import Path

import pandas as pd

CLASSES = ["BE WTR", "Coca-Cola", "Sprite"]


def class_of(task: str) -> str | None:
    for key in CLASSES:
        if key in task:
            return key
    if "Lemon" in task:
        return "LemonTea/unknown"
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--min-per-class", type=int, default=60)
    ap.add_argument("--calibration-per-class", type=int, default=5)
    ap.add_argument("--manifest", type=Path, default=None)
    args = ap.parse_args()

    errors, warnings = [], []
    root = args.root
    if not (root / "meta/info.json").exists():
        print(json.dumps({"errors": [f"missing {root}/meta/info.json"], "warnings": []}, indent=2))
        return 1
    info = json.loads((root / "meta/info.json").read_text())
    features = info.get("features", {})
    cameras = sorted(k for k in features if k.startswith("observation.images."))
    fps = info.get("fps")
    state_dim = features.get("observation.state", {}).get("shape", [None])[0]
    action_dim = features.get("action", {}).get("shape", [None])[0]

    if "observation.images.front" not in cameras:
        errors.append("missing observation.images.front")
    if "observation.images.wrist_right" not in cameras:
        errors.append("missing observation.images.wrist_right (active wrist)")
    if "observation.images.wrist_left" not in cameras:
        warnings.append("missing observation.images.wrist_left (optional control view)")
    if fps is None or not (20 <= float(fps) <= 35):
        warnings.append(f"unexpected fps: {fps}")
    if state_dim not in (None, 16):
        warnings.append(f"state dim {state_dim} != 16 (JCR_MMR_002 profile)")
    if action_dim not in (None, 16):
        warnings.append(f"action dim {action_dim} != 16 (JCR_MMR_002 profile)")

    ep_files = glob.glob(str(root / "meta/episodes/*"))
    if not ep_files:
        errors.append("missing meta/episodes/*")
        print(json.dumps({"errors": errors, "warnings": warnings}, indent=2))
        return 1
    episodes = pd.read_parquet(ep_files[0])
    tasks = pd.read_parquet(root / "meta/tasks.parquet").reset_index()
    task_by_index = dict(zip(tasks["task_index"], tasks["task"]))

    ep_counts, frame_counts = Counter(), Counter()
    unknown = []
    for _, row in episodes.iterrows():
        task = str(row["tasks"][0]) if hasattr(row["tasks"], "__len__") else str(row["tasks"])
        if not task or task == "nan":
            task = str(task_by_index.get(int(row.get("task_index", -1)), ""))
        cls = class_of(task)
        if cls is None:
            unknown.append(int(row["episode_index"]))
            continue
        ep_counts[cls] += 1
        frame_counts[cls] += int(row["length"])

    summary = {
        "root": str(root),
        "fps": fps,
        "cameras": cameras,
        "state_dim": state_dim,
        "action_dim": action_dim,
        "episodes": len(episodes),
        "per_class": {
            cls: {"episodes": ep_counts.get(cls, 0), "frames": frame_counts.get(cls, 0)}
            for cls in CLASSES
        },
        "unknown_episodes": len(unknown),
    }

    for cls in CLASSES:
        if ep_counts.get(cls, 0) < args.min_per_class:
            errors.append(f"{cls}: {ep_counts.get(cls, 0)} episodes < {args.min_per_class}")
    if "LemonTea/unknown" in ep_counts:
        warnings.append(f"LemonTea/unknown episodes present: {ep_counts['LemonTea/unknown']} (excluded from the 3-class test)")
    if unknown:
        warnings.append(f"episodes with no recognised task string: {len(unknown)}")

    known = [ep_counts.get(c, 0) for c in CLASSES]
    if min(known) > 0 and max(known) / min(known) > 1.2:
        warnings.append(f"class imbalance: {dict(zip(CLASSES, known))} (max/min > 1.2)")

    if args.manifest:
        if not args.manifest.exists():
            errors.append(f"manifest not found: {args.manifest}")
        else:
            try:
                import yaml

                manifest = yaml.safe_load(args.manifest.read_text())
                cal = manifest.get("calibration", {}).get("episode_ids", {})
                for cls in CLASSES:
                    ids = cal.get(cls, []) if isinstance(cal, dict) else []
                    if len(ids) < args.calibration_per_class:
                        warnings.append(
                            f"calibration.{cls}: {len(ids)} episodes listed, expected {args.calibration_per_class}"
                        )
                summary["manifest"] = str(args.manifest)
            except Exception as exc:  # noqa: BLE001
                warnings.append(f"manifest could not be read: {type(exc).__name__}: {exc}")
    else:
        warnings.append("no --manifest: calibration episodes are not verified")

    result = {"errors": errors, "warnings": warnings, "summary": summary}
    print(json.dumps(result, indent=2))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
