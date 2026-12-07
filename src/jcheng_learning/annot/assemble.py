"""把 annotate.py 的 JSONL 组装为长表 detections.parquet(一框一行)。

用法(yolo 或 lingbotvla env): python assemble.py [--config config.yaml]
"""
import argparse
import json
import os

import pyarrow as pa
import pyarrow.parquet as pq

from .common import load_config

SCHEMA = pa.schema([
    ("camera", pa.string()), ("index", pa.int64()), ("ep", pa.int64()), ("fr", pa.int64()),
    ("det_i", pa.int32()), ("x1", pa.float32()), ("y1", pa.float32()),
    ("x2", pa.float32()), ("y2", pa.float32()), ("det_conf", pa.float32()),
    ("brand_idx", pa.int32()), ("margin", pa.float32()),
    ("via_color", pa.bool_()), ("neg_hit", pa.bool_()),
])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(os.path.dirname(__file__), "config", "jcr_mmr_002_bottle_owner-teleop.yaml"))
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    out_dir = cfg["out_dir"]

    cols = {name: [] for name in SCHEMA.names}
    cameras = []
    for cam in ("front", "wrist_left", "wrist_right"):
        p = os.path.join(out_dir, f"annot_{cam}.jsonl")
        if not os.path.exists(p):
            print(f"跳过 {cam}: 无 {p}")
            continue
        n_frames = 0
        with open(p) as f:
            for line in f:
                r = json.loads(line)
                for di, b in enumerate(r["b"]):
                    x1, y1, x2, y2, conf, bidx, margin, via, neg = b
                    cols["camera"].append(cam)
                    cols["index"].append(r["i"])
                    cols["ep"].append(r["ep"])
                    cols["fr"].append(r["fr"])
                    cols["det_i"].append(di)
                    cols["x1"].append(x1)
                    cols["y1"].append(y1)
                    cols["x2"].append(x2)
                    cols["y2"].append(y2)
                    cols["det_conf"].append(conf)
                    cols["brand_idx"].append(bidx)
                    cols["margin"].append(margin)
                    cols["via_color"].append(bool(via))
                    cols["neg_hit"].append(bool(neg))
                n_frames += 1
        cameras.append((cam, n_frames, os.path.exists(p + ".done")))
        print(f"{cam}: {n_frames} 帧, {len(cols['camera'])} 框(累计)")

    table = pa.table({k: pa.array(cols[k], type=t) for k, t in zip(SCHEMA.names, SCHEMA.types)},
                     schema=SCHEMA)
    pq.write_table(table, os.path.join(out_dir, "detections.parquet"))
    meta = {"cameras": {c: {"annotated_frames": n, "complete": done} for c, n, done in cameras},
            "brands": {cam: json.load(open(os.path.join(out_dir, f"annot_{cam}.brands.json")))["brands"]
                       for cam, _, _ in cameras}}
    json.dump(meta, open(os.path.join(out_dir, "detections_meta.json"), "w"), indent=1)
    print(f"写出 detections.parquet: {table.num_rows} 框")


if __name__ == "__main__":
    main()
