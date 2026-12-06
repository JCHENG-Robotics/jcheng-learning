#!/usr/bin/env python3
"""OCU Closure L3 — offline replay of a real historical episode.

OFFLINE ONLY. Reads a local native dataset, verifies its SHA256SUMS and writes
a structured replay report. It never publishes a command or opens a device.

Usage:
    JCHENG_OCU_REAL_DATASET=/path/to/dataset \
      python3 scripts/ocu_l3_replay_evidence.py --episode ep_0000 --out report.json
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jcheng_learning.replay import replay_observation  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=os.environ.get("JCHENG_OCU_REAL_DATASET", ""))
    parser.add_argument("--episode", default="ep_0000")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    if not args.dataset:
        print("JCHENG_OCU_REAL_DATASET or --dataset is required", file=sys.stderr)
        return 2
    report = replay_observation(args.dataset, args.episode)
    payload = {
        "task": "OCU-20261206-CLOSURE",
        "workstream": "L3",
        "offline_only": True,
        "hardware_access": False,
        "replay": report.to_dict(),
        "replay_checked_twice": (
            report.digest
            == replay_observation(args.dataset, args.episode).digest
        ),
    }
    text = json.dumps(payload, indent=2, sort_keys=True)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
        print(f"wrote {out}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
