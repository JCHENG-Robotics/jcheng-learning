import json
import sys

import pyarrow.parquet as pq

from jcheng_learning.annot import assemble


def test_assemble_jsonl_to_parquet(tmp_path, monkeypatch):
    out = tmp_path / "out"
    out.mkdir()
    line = {
        "i": 0, "ep": 0, "fr": 0,
        "b": [[1.0, 2.0, 3.0, 4.0, 0.9, 1, 0.1, False, False]],
    }
    (out / "annot_front.jsonl").write_text(json.dumps(line) + "\n", encoding="utf-8")
    (out / "annot_front.brands.json").write_text(
        json.dumps({"brands": ["coke", "fanta", "glass", "sprite"]}), encoding="utf-8")
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(f"dataset_root: {tmp_path}\nout_dir: {out}\n", encoding="utf-8")

    monkeypatch.setattr(sys, "argv", ["assemble", "--config", str(cfg)])
    assemble.main()

    table = pq.read_table(out / "detections.parquet")
    assert table.num_rows == 1
    assert table.column("camera").to_pylist() == ["front"]
    assert table.column("brand_idx").to_pylist() == [1]
    assert table.column("det_conf").to_pylist() == [0.8999999761581421]
