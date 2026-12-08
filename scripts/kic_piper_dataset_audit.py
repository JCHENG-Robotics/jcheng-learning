#!/usr/bin/env python3
"""KIC-20261208-G1: read-only PiPER LeRobot dataset semantic audit.

The source dataset is never modified.  The output is a JSON manifest with a
data/metadata fingerprint, per-episode timing checks, raw ranges and candidate
canonical mappings.  The default candidate is the recorder's calibrated
RANGE_M100_100 mapping; degree and radian interpretations are retained as
negative controls, not defaults.

Usage:
    PYTHONPATH=src python3 scripts/kic_piper_dataset_audit.py \
      --dataset /path/to/lerobot-v3-dataset \
      --out evidence/20261208_kic/dataset-audit.json \
      --applicability INFERRED
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jcheng_learning.lerobot.piper_semantics import (  # noqa: E402
    PROFILES,
    audit_dataset,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--applicability",
        default="UNKNOWN",
        choices=("VERIFIED", "DOCUMENTED", "MEASURED", "DERIVED", "INFERRED", "AMBIGUOUS", "UNKNOWN"),
        help="dataset-level applicability of the preferred mapping",
    )
    parser.add_argument("--mapping", action="append", default=None)
    parser.add_argument("--evidence", action="append", default=[])
    args = parser.parse_args()
    mapping_ids = args.mapping or list(PROFILES)
    result = audit_dataset(
        Path(args.dataset),
        mapping_ids=mapping_ids,
        applicability=args.applicability,
        recorder_evidence=args.evidence,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(out)
    print(result["dataset_fingerprint"]["fingerprint"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
