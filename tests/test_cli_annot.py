import os
import subprocess
import sys
import types
from argparse import Namespace
from pathlib import Path

import pytest

from jcheng_learning import cli


def test_annot_group_lists_subcommands(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["annot", "--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    for name in ("annotate", "assemble", "qa", "audit"):
        assert name in out


def test_annotate_forwards_argv(monkeypatch):
    calls = []
    fake = types.ModuleType("jcheng_learning.annot.annotate")
    fake.main = lambda argv: calls.append(list(argv)) or 0
    monkeypatch.setitem(sys.modules, "jcheng_learning.annot.annotate", fake)
    code = cli._cmd_annot_annotate(
        Namespace(config=None, camera="front", only_episodes="0,1", limit_model_frames=5)
    )
    assert code == 0
    assert calls == [
        ["--camera", "front", "--only-episodes", "0,1", "--limit-model-frames", "5"]
    ]


def test_audit_forwards_argv(monkeypatch):
    calls = []
    fake = types.ModuleType("jcheng_learning.annot.audit")
    fake.main = lambda argv: calls.append(list(argv)) or 0
    monkeypatch.setitem(sys.modules, "jcheng_learning.annot.audit", fake)
    code = cli._cmd_annot_audit(
        Namespace(
            config="cfg.yaml",
            dataset_root="data",
            annot_dir="out",
            brands="coke,fanta",
            fps=25.0,
            image_size=[640, 480],
            top_strip_y1=70,
            shelf_band=[150, 360],
            start_window=[1.0, 3.0],
            end_window=[-3.0, -1.0],
            min_support=15,
            close_hi=0.3,
            close_lo=0.1,
            close_hold=20,
            verify_videos=True,
            json="audit.json",
            no_report=True,
        )
    )
    assert code == 0
    argv = calls[0]
    assert argv[:2] == ["--config", "cfg.yaml"]
    for flag, value in (
        ("--dataset-root", "data"),
        ("--annot-dir", "out"),
        ("--brands", "coke,fanta"),
        ("--fps", "25.0"),
        ("--image-size", "640"),
        ("--shelf-band", "150"),
        ("--start-window", "1.0"),
        ("--end-window", "-3.0"),
        ("--min-support", "15"),
        ("--close-hi", "0.3"),
        ("--json", "audit.json"),
    ):
        assert flag in argv and value in argv
    assert "--verify-videos" in argv and "--no-report" in argv


def test_cli_import_does_not_load_heavy_annot_modules():
    src = Path(__file__).resolve().parents[1] / "src"
    code = (
        "import sys, jcheng_learning.cli; "
        "bad=[m for m in sys.modules if m in "
        "{'jcheng_learning.annot.annotate','jcheng_learning.annot.detector',"
        "'jcheng_learning.annot.qa','jcheng_learning.annot.audit'}]; "
        "print(bad); raise SystemExit(1 if bad else 0)"
    )
    env = {**os.environ, "PYTHONPATH": str(src)}
    result = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr
