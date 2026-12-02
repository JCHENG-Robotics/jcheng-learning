#!/usr/bin/env python3
"""Verify all 8 raw LeRobot exports load with video features."""
from __future__ import annotations
import argparse, json
from pathlib import Path

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    rows = []
    for d in sorted(p for p in args.raw_root.iterdir() if p.is_dir()):
        try:
            ds = LeRobotDataset(f"local/{d.name}", root=str(d))
            item = ds[len(ds) - 1]
            shapes = {k: list(v.shape) for k, v in item.items() if hasattr(v, "shape")}
            rows.append({"dataset": d.name, "episodes": len(ds.meta.episodes),
                         "frames": len(ds), "fps": ds.fps,
                         "tasks": int(len(ds.meta.tasks)) if hasattr(ds.meta, "tasks") else None,
                         "cameras": [k for k in shapes if k.startswith("observation.images.")],
                         "last_item_shapes": shapes, "loadable": True})
        except Exception as e:  # noqa: BLE001
            rows.append({"dataset": d.name, "loadable": False, "error": str(e)[:300]})
    args.out.write_text(json.dumps({"datasets": rows}, indent=2) + "\n")
    print(json.dumps([{k: r[k] for k in ("dataset", "loadable", "frames", "cameras") if k in r} for r in rows], indent=2))
    return 0 if all(r["loadable"] for r in rows) else 1

if __name__ == "__main__":
    raise SystemExit(main())
