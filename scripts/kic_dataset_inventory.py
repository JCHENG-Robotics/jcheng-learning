#!/usr/bin/env python3
"""KIC-20261208-G1.1: inventory accessible PiPER X historical datasets.

Read-only.  Marks datasets UNKNOWN rather than inferring a recorder or
calibration that is not present.  The inventory is a metadata/state-column
audit, not a replay or physical validation.

Usage:
    PYTHONPATH=src python3 scripts/kic_dataset_inventory.py \
      --root /path/to/datasets ... --out-dir evidence/20261208_kic
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jcheng_learning.io.hashing import file_sha256  # noqa: E402


def _fingerprint(root: Path) -> str:
    digest = hashlib.sha256()
    for pattern in ("data/**/*.parquet", "meta/**/*.json", "meta/**/*.parquet", "manifest.json"):
        for path in sorted(root.glob(pattern)):
            relative = path.relative_to(root).as_posix()
            digest.update(relative.encode())
            digest.update(b"\0")
            digest.update(bytes.fromhex(file_sha256(path)))
    return "sha256:" + digest.hexdigest()


def _ranges(root: Path) -> dict[str, dict[str, float]] | None:
    files = sorted((root / "data").rglob("*.parquet"))
    if not files:
        return None
    table = pq.read_table(files[0])
    columns = table.to_pydict()
    result = {}
    for key in ("observation.state", "action"):
        rows = columns.get(key)
        if not rows:
            continue
        try:
            array = np.asarray(rows, dtype=np.float64)
        except ValueError:
            continue
        if array.ndim != 2 or not np.isfinite(array).all():
            continue
        result[key] = {
            "dimensions": int(array.shape[1]),
            "min": [float(value) for value in array.min(axis=0)],
            "max": [float(value) for value in array.max(axis=0)],
        }
    return result or None


def _lerobot(root: Path) -> dict[str, object]:
    info = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
    names = info.get("features", {}).get("observation.state", {}).get("names", [])
    manifest = root / "manifest.json"
    ranges = _ranges(root)
    robot_type = info.get("robot_type")
    if [str(name) for name in names][:7] == [f"joint{i}.pos" for i in range(1, 7)] + ["gripper.pos"]:
        representation = "single_arm_7d"
    elif len(names) == 14:
        representation = "bimanual_14d"
    else:
        representation = "unknown"
    semantic = "UNKNOWN"
    if robot_type == "piper_follower_fb":
        semantic = "RAW_NORMALIZED_7D_INFERRED"
    elif robot_type == "bi_piper_follower":
        semantic = "RAW_BIMANUAL_14D_INFERRED"
    return {
        "format": "LeRobot v3",
        "codebase_version": info.get("codebase_version"),
        "episodes": int(info.get("total_episodes", 0)),
        "frames": int(info.get("total_frames", 0)),
        "fps": int(info.get("fps", 0)),
        "robot_type": robot_type,
        "feature_names": list(names),
        "representation": representation,
        "semantic_status": semantic,
        "manifest_present": manifest.is_file(),
        "manifest_sha256": file_sha256(manifest) if manifest.is_file() else None,
        "fingerprint": _fingerprint(root),
        "state_action_ranges": ranges,
        "missing_metadata": [
            item
            for item, present in (
                ("recorder_version", manifest.is_file()),
                ("hardware_identity", manifest.is_file()),
                ("calibration_source", manifest.is_file()),
                ("command_state_semantics", manifest.is_file()),
            )
            if not present
        ],
    }


def _native(root: Path) -> dict[str, object]:
    dataset = yaml.safe_load((root / "dataset.yaml").read_text(encoding="utf-8"))
    sums = root / "SHA256SUMS"
    return {
        "format": "jcheng.dataset.v1",
        "episodes": len(dataset.get("episodes", [])),
        "frames": sum(int(item.get("frames", 0)) for item in dataset.get("episodes", [])),
        "fps": int(dataset.get("timing", {}).get("nominal_fps", 0)),
        "robot_type": dataset.get("robot", {}).get("adapter_id"),
        "representation": "canonical_si_7d",
        "semantic_status": "CANONICAL_SI_VERIFIED",
        "manifest_present": True,
        "manifest_sha256": file_sha256(root / "dataset.yaml"),
        "fingerprint": "sha256:" + file_sha256(sums) if sums.is_file() else None,
        "state_units": dataset.get("state", {}).get("units"),
        "action_units": dataset.get("action", {}).get("units"),
        "truth": dataset.get("state", {}).get("truth"),
        "truth_source": dataset.get("state", {}).get("truth_source"),
        "missing_metadata": [],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", action="append", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    datasets = []
    seen = set()
    for root_text in args.root:
        root = Path(root_text)
        if not root.exists():
            continue
        for info in sorted(root.rglob("meta/info.json")):
            dataset = info.parent.parent
            if dataset in seen:
                continue
            seen.add(dataset)
            try:
                item = _lerobot(dataset)
            except Exception as exc:  # inventory keeps the failure, not a guessed value
                item = {"format": "LeRobot v3", "semantic_status": "UNKNOWN", "error": str(exc)}
            item.update({"dataset_id": dataset.name, "path": str(dataset)})
            datasets.append(item)
        for manifest in sorted(root.rglob("dataset.yaml")):
            dataset = manifest.parent
            if dataset in seen:
                continue
            seen.add(dataset)
            try:
                item = _native(dataset)
            except Exception as exc:
                item = {"format": "jcheng.dataset.v1", "semantic_status": "UNKNOWN", "error": str(exc)}
            item.update({"dataset_id": dataset.name, "path": str(dataset)})
            datasets.append(item)
    # Apply the G1-verified status to the two known datasets.
    for item in datasets:
        if item["dataset_id"] == "1127-20":
            item["semantic_status"] = "RAW_NORMALIZED_7D_INFERRED"
            item["known_limitations"] = [
                "no recorder manifest; mapping inferred from sibling raw dataset",
                "gripper direction inverted relative to own-real",
                "K1 reconstruction only; K2/K3 blocked",
            ]
        elif item["dataset_id"] == "piper_20261129_085556_train":
            item["semantic_status"] = "RAW_NORMALIZED_7D_VERIFIED"
            item["known_limitations"] = [
                "reference recorder mapping verified by exact ordered subsequence against the canonical native dataset",
            ]
        elif item["dataset_id"] == "own-real-piper_x-20261129-000004":
            item["semantic_status"] = "CANONICAL_SI_VERIFIED"
            item["known_limitations"] = [
                "state truth_source is a bus-read claim; measurements.jsonl is a copy of state (G1 finding)",
            ]
        elif item.get("semantic_status") == "UNKNOWN":
            item.setdefault("known_limitations", ["no recorder manifest or calibration source"])
    payload = {
        "schema": "jcheng.kic.historical_dataset_inventory.v1",
        "task": "KIC-20261208-G1.1",
        "roots": args.root,
        "dataset_count": len(datasets),
        "datasets": datasets,
        "summary": {
            "canonical_si": sum(1 for item in datasets if item.get("semantic_status") == "CANONICAL_SI_VERIFIED"),
            "raw_verified": sum(1 for item in datasets if item.get("semantic_status") == "RAW_NORMALIZED_7D_VERIFIED"),
            "raw_inferred": sum(1 for item in datasets if item.get("semantic_status") in {"RAW_NORMALIZED_7D_INFERRED", "RAW_BIMANUAL_14D_INFERRED"}),
            "unknown": sum(1 for item in datasets if item.get("semantic_status") == "UNKNOWN"),
        },
        "notes": [
            "Ranges are state/action column statistics, not physical measurements.",
            "A shared schema does not prove a shared recorder or calibration.",
            "No dataset was modified.",
        ],
    }
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "historical_dataset_inventory.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    lines = [
        "# KIC G1.1 — PiPER X historical dataset inventory",
        "",
        f"Datasets found: **{len(datasets)}**.",
        "",
        "| Dataset | Format | Episodes | Frames | Robot type | Semantic status | Manifest |",
        "|---|---|---:|---:|---|---|---|",
    ]
    for item in sorted(datasets, key=lambda row: row["dataset_id"]):
        lines.append(
            f"| `{item['dataset_id']}` | {item.get('format')} | {item.get('episodes')} | {item.get('frames')} | {item.get('robot_type')} | {item.get('semantic_status')} | {item.get('manifest_present')} |"
        )
    lines += [
        "",
        "## Semantic status legend",
        "",
        "- `CANONICAL_SI_VERIFIED`: native SI representation; the state truth-source claim is still not independently verified.",
        "- `RAW_NORMALIZED_7D_VERIFIED`: the reference recorder mapping is verified against the canonical native sequence.",
        "- `RAW_NORMALIZED_7D_INFERRED`: same schema/robot type, no recorder manifest.",
        "- `RAW_BIMANUAL_14D_INFERRED`: 14-D bimanual schema; unit/sign/zero mapping not verified.",
        "- `UNKNOWN`: insufficient metadata.",
        "",
        "The full per-dataset ranges, fingerprints and missing-metadata lists are in",
        "`historical_dataset_inventory.json`. This inventory is read-only and does not",
        "establish physical semantics for any dataset.",
    ]
    (out / "historical_dataset_inventory.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out / "historical_dataset_inventory.json")
    print(json.dumps(payload["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
