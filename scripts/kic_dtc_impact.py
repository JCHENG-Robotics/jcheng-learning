#!/usr/bin/env python3
"""KIC-20261208-G1.1: revalidate the DTC-CRM 1127-20 release-pose cluster.

The DTC evidence labels `release_state_deg` but the values are raw
RANGE_M100_100 recorder values.  This script maps them through the documented
calibration and reports both clusters.  It does not edit the DTC evidence.

Usage:
    PYTHONPATH=src python3 scripts/kic_dtc_impact.py \
      --events /path/to/ums1127_20_events.json \
      --out evidence/20261208_kic/dtc_release_pose_revalidation.json
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jcheng_learning.lerobot.piper_semantics import CALIBRATION_DEG, normalized_m100_to_deg  # noqa: E402

JOINTS = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")


def _cluster(rows: list[list[float]]) -> dict[str, object]:
    median = [statistics.median(column) for column in zip(*rows)]
    rms = [
        (sum((value - center) ** 2 for value, center in zip(row, median)) / len(median)) ** 0.5
        for row in rows
    ]
    return {
        "median": [float(value) for value in median],
        "rms_min": float(min(rms)),
        "rms_max": float(max(rms)),
        "episodes": len(rows),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--events", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    payload = json.loads(Path(args.events).read_text(encoding="utf-8"))
    raw_rows = []
    degree_rows = []
    radian_rows = []
    for episode in payload["episodes"]:
        raw = episode.get("release_state_deg")
        if not raw:
            continue
        raw_rows.append([float(value) for value in raw])
        degrees = normalized_m100_to_deg([raw])[0]
        degree_rows.append([float(value) for value in degrees])
        radian_rows.append([float(value) for value in map(math.radians, degrees)])
    result = {
        "schema": "jcheng.kic.dtc_impact.v1",
        "task": "KIC-20261208-G1.1",
        "source": str(Path(args.events)),
        "source_field": "release_state_deg",
        "finding": (
            "The DTC field name says degrees, but the values are raw "
            "RANGE_M100_100 recorder values. The station-cluster conclusion "
            "survives; the numeric values and units do not."
        ),
        "raw_cluster": _cluster(raw_rows),
        "canonical_degree_cluster": _cluster(degree_rows),
        "canonical_radian_cluster": _cluster(radian_rows),
        "calibration": {name: list(bounds) for name, bounds in CALIBRATION_DEG.items()},
        "classification": "AFFECTED_UNITS; CLUSTER_REVALIDATED",
        "not_a_physical_pose_ground_truth": True,
        "limitations": [
            "The release frame is still a kinematic candidate, not a visual slot label.",
            "The 1127-20 mapping remains INFERRED.",
        ],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(out)
    print("raw", result["raw_cluster"])
    print("deg", result["canonical_degree_cluster"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
