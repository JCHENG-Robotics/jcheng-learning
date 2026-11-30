"""Integration tests for the M2 diagnostics with fake torch/lerobot modules.

The gate runs the test extra only, so these tests install minimal fakes and
exercise the real rollout/evaluation loops, aggregation and JSON output without
a GPU, lerobot or the real dataset.
"""

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from jcheng_learning.evaluate import evaluate_checkpoint
from jcheng_learning.rollout import rollout_checkpoint


class FakeTensor:
    def __init__(self, value, dtype=np.float32):
        self.array = np.asarray(value, dtype=dtype)
        self.dtype = dtype

    def __array__(self, dtype=None):
        if dtype is None:
            return self.array
        return self.array.astype(dtype)


class FakeOutput:
    def __init__(self, array):
        self.array = np.asarray(array, dtype=np.float32)
        self.ndim = 2

    def detach(self):
        return self

    def float(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.array


class FakePolicy:
    chunk_size = 2

    def __init__(self):
        self.config = types.SimpleNamespace(chunk_size=self.chunk_size)

    @classmethod
    def from_pretrained(cls, path):
        return cls()

    def to(self, device):
        return self

    def eval(self):
        return self

    def predict_action_chunk(self, batch):
        state = np.asarray(batch["observation.state"], dtype=np.float32)
        return FakeOutput(np.tile(state, (self.chunk_size, 1)))


class FakeDataset:
    frames = 4

    def __init__(self, repo_id, root=None, delta_timestamps=None):
        assert delta_timestamps is not None
        assert (Path(root) / "meta" / "info.json").is_file()
        self.samples = []
        for index in range(self.frames):
            last = index == self.frames - 1
            action = [[index, index], [index, index] if last else [index + 1, index + 1]]
            self.samples.append(
                {
                    "observation.state": FakeTensor([index, index]),
                    "observation.images.top": FakeTensor([[index]], dtype=np.uint8),
                    "observation.images.left_wrist": FakeTensor(
                        [[index]], dtype=np.uint8
                    ),
                    "action": FakeTensor(action),
                    "action_is_pad": FakeTensor([False, last], dtype=bool),
                    "task": "pick",
                }
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return dict(self.samples[index])


def _install_fakes(monkeypatch, chunk_size=2, frames=4):
    torch = types.ModuleType("torch")

    class InferenceMode:
        def __enter__(self):
            return None

        def __exit__(self, *exc):
            return False

    torch.inference_mode = lambda: InferenceMode()
    torch.manual_seed = lambda seed: None
    torch.cuda = types.SimpleNamespace(
        is_available=lambda: True, manual_seed_all=lambda seed: None
    )
    torch.as_tensor = lambda value, dtype=None: FakeTensor(value)
    monkeypatch.setitem(sys.modules, "torch", torch)

    FakePolicy.chunk_size = chunk_size
    FakeDataset.frames = frames
    dataset_module = types.ModuleType("lerobot.datasets.lerobot_dataset")
    dataset_module.LeRobotDataset = FakeDataset
    factory = types.ModuleType("lerobot.policies.factory")
    factory.make_pre_post_processors = lambda *args, **kwargs: (
        lambda sample: sample,
        lambda output: output,
    )
    smolvla = types.ModuleType("lerobot.policies.smolvla.modeling_smolvla")
    smolvla.SmolVLAPolicy = FakePolicy

    monkeypatch.setitem(sys.modules, "lerobot", types.ModuleType("lerobot"))
    monkeypatch.setitem(sys.modules, "lerobot.datasets", types.ModuleType("lerobot.datasets"))
    monkeypatch.setitem(sys.modules, "lerobot.datasets.lerobot_dataset", dataset_module)
    monkeypatch.setitem(sys.modules, "lerobot.policies", types.ModuleType("lerobot.policies"))
    monkeypatch.setitem(sys.modules, "lerobot.policies.factory", factory)
    monkeypatch.setitem(
        sys.modules, "lerobot.policies.smolvla", types.ModuleType("lerobot.policies.smolvla")
    )
    monkeypatch.setitem(sys.modules, "lerobot.policies.smolvla.modeling_smolvla", smolvla)


def _dataset_root(tmp_path: Path) -> Path:
    root = tmp_path / "dataset"
    (root / "meta").mkdir(parents=True)
    info = {
        "fps": 30,
        "features": {
            "observation.images.top": {},
            "observation.images.left_wrist": {},
            "observation.state": {},
            "action": {},
        },
        "total_episodes": 1,
        "total_frames": 4,
    }
    (root / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")
    return root


def test_rollout_feedback_and_chunked_curves(monkeypatch, tmp_path):
    _install_fakes(monkeypatch, frames=5)
    root = _dataset_root(tmp_path)
    payload = rollout_checkpoint(
        checkpoint=tmp_path / "ckpt",
        dataset_root=root,
        out=tmp_path / "rollout.json",
        jsonl_out=tmp_path / "rollout.jsonl",
    )
    assert payload["schema"] == "jcheng.m2.rollout.v1"
    assert payload["protocol"]["modes"] == ["feedback", "chunked"]
    assert payload["metrics"]["feedback"]["steps"] == 5
    # The fake policy returns the current state, so the feedback error grows by
    # one unit per step while the state stays at frame 0.
    assert payload["metrics"]["feedback"]["error_by_step"] == pytest.approx(
        [0.0, 1.0, 2.0, 3.0, 4.0]
    )
    assert payload["metrics"]["feedback"]["state_error_by_step"] == pytest.approx(
        [0.0, 1.0, 2.0, 3.0, 4.0]
    )
    chunked = payload["metrics"]["chunked"]
    assert chunked["chunks"] == 3
    assert chunked["steps"] == 5
    assert chunked["error_by_chunk_step"] == pytest.approx([0.0, 1.0])
    assert chunked["count_by_chunk_step"] == [3, 2]
    rows = (tmp_path / "rollout.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(rows) == 10
    assert {json.loads(row)["mode"] for row in rows} == {"feedback", "chunked"}


def test_teacher_eval_padding_aware_metrics(monkeypatch, tmp_path):
    _install_fakes(monkeypatch)
    root = _dataset_root(tmp_path)
    payload = evaluate_checkpoint(
        checkpoint=tmp_path / "ckpt",
        val_root=root,
        out=tmp_path / "eval.json",
        samples=4,
        split="train",
        sample_mode="uniform",
        jsonl_out=tmp_path / "eval.jsonl",
    )
    metrics = payload["metrics"]
    # Legacy definitions keep the padded step; *_valid drops it.
    assert metrics["n_samples"] == 4
    assert metrics["steps"] == 8
    assert metrics["valid_steps"] == 7
    assert metrics["padded_steps"] == 1
    assert metrics["action_mae"] == pytest.approx(6.0 / 16.0)
    assert metrics["action_mae_valid"] == pytest.approx(6.0 / 14.0)
    assert metrics["action_mae_first_step"] == pytest.approx(0.0)
    assert metrics["action_mae_first_step"] == metrics["mae_by_step"][0]
    assert metrics["mae_by_step"][0] == pytest.approx(0.0)
    assert metrics["mae_by_step"][1] == pytest.approx(1.0)
    assert metrics["action_dim"] == 2
    assert len(metrics["per_dim_mae"]) == 2
    assert len(metrics["per_dim_mae_valid"]) == 2
    assert metrics["count_by_step"] == [4, 3]
    assert payload["val_dataset"]["split"] == "train"
    assert payload["val_dataset"]["sample_mode"] == "uniform"
    assert all(
        item.startswith("Training-split frames") or "Teacher-forced" in item
        for item in payload["limitations"]
        if "Training-split" in item or "Teacher-forced" in item
    )
    rows = (tmp_path / "eval.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(rows) == 4
    assert all(json.loads(row)["split"] == "train" for row in rows)
    assert all(
        "action_mae_first_step_rad" in json.loads(row) for row in rows
    )
