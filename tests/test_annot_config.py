from pathlib import Path

import numpy as np
import pytest

from jcheng_learning.annot import common
from jcheng_learning.annot.common import gripper_close_events, load_config, task_to_brand

CFG = Path(common.__file__).with_name("config") / "jcr_mmr_002_bottle_owner-teleop.yaml"


def test_load_config_expands_env(tmp_path, monkeypatch):
    monkeypatch.setenv("JCR_MMR_002_DATASET_ROOT", str(tmp_path / "1015"))
    monkeypatch.setenv("JCR_MMR_002_AGENT_ROOT", str(tmp_path / "agent"))
    monkeypatch.setenv("JCR_MMR_002_ANNOT_OUT", str(tmp_path / "out"))
    cfg = load_config(CFG)
    assert cfg["dataset_root"] == str(tmp_path / "1015")
    assert cfg["refs_dir"] == str(tmp_path / "agent" / "YOLO-World" / "refs")
    assert cfg["weights"] == str(tmp_path / "agent" / "YOLO-World" / "yolov8m-worldv2.pt")
    assert cfg["out_dir"] == str(tmp_path / "out")
    assert cfg["imgsz"] == 1280
    assert cfg["brands"] == ["coke", "fanta", "glass", "sprite"]


def test_load_config_requires_dataset(monkeypatch):
    monkeypatch.delenv("JCR_MMR_002_DATASET_ROOT", raising=False)
    with pytest.raises(ValueError, match="JCR_MMR_002_DATASET_ROOT"):
        load_config(CFG)


def test_load_config_default_out(tmp_path, monkeypatch):
    monkeypatch.setenv("JCR_MMR_002_DATASET_ROOT", str(tmp_path / "1015"))
    monkeypatch.delenv("JCR_MMR_002_ANNOT_OUT", raising=False)
    cfg = load_config(CFG)
    assert cfg["out_dir"] == "annot_out"


def test_task_to_brand():
    rules = {"Coca-Cola": "coke", "Sprite": "sprite"}
    assert task_to_brand("pick the Coca-Cola bottle", rules) == "coke"
    assert task_to_brand("SPRITE", rules) == "sprite"
    with pytest.raises(ValueError, match="task"):
        task_to_brand("water", rules)


def test_gripper_close_events():
    action = np.full((10, 16), 0.5, dtype=np.float32)
    action[2:6, 14] = 0.05          # left gripper closes from frame 2, held 4
    events = gripper_close_events(action, hi=0.3, lo=0.1, hold_frames=3)
    assert events == [(2, "left")]

    action2 = np.full((10, 16), 0.5, dtype=np.float32)
    action2[3:5, 15] = 0.05         # right closes but is held only 2 < 3
    assert gripper_close_events(action2, hi=0.3, lo=0.1, hold_frames=3) == []
