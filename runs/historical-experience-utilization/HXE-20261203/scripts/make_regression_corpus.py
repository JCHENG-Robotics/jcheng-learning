#!/usr/bin/env python3
"""Build an external historical regression corpus manifest from the JCR_MMR_002 cache."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import numpy as np, pandas as pd, yaml

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True, type=Path)
    ap.add_argument("--profile", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--max-per-dataset", type=int, default=1)
    args = ap.parse_args()
    prof = yaml.safe_load(args.profile.read_text())
    joints = [{"name": j["name"], "lower": j["lower"], "upper": j["upper"]} for j in prof["joints"]]
    idx = pd.read_parquet(args.cache / "episode_index.parquet")
    episodes = []
    for ds, g in idx.groupby("dataset_id", sort=True):
        for r in g.head(args.max_per_dataset).itertuples():
            p = args.cache / "episodes" / ds / f"{r.episode_id}.npz"
            z = np.load(p)
            a = z["action"].astype(np.float32)
            episodes.append({"id": f"{ds}/{r.episode_id}", "session": ds, "npz": str(p),
                             "start": 0, "end": int(len(a)),
                             "action_sha256": hashlib.sha256(a.tobytes()).hexdigest()})
    manifest = {"schema": "jcheng.system.historical-corpus.v1",
                "description": "External JCR_MMR_002 corpus for offline system regression; not committed",
                "joints": joints, "episodes": episodes}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"episodes": len(episodes), "datasets": len(set(e["session"] for e in episodes)),
                      "out": str(args.out)}, indent=2))
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
