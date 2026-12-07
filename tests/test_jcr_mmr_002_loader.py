import json
import struct
from dataclasses import dataclass

import pytest

from jcheng_learning.jcr_mmr_002_order import B3_ACTION_FIELDS

RAW_ACTION_NAMES = tuple(
    f"teleop_arm.left_arm_joint_{i}" for i in range(1, 8)
) + tuple(
    f"teleop_arm.right_arm_joint_{i}" for i in range(1, 8)
) + ("teleop_gripper.left_gripper", "teleop_gripper.right_gripper")

pytest.importorskip("lerobot.policies")

from lerobot.inference import FeatureSpec  # noqa: E402


def _write_safetensors(path, shapes):
    header = {}
    offset = 0
    for name, shape in shapes.items():
        count = 1
        for dim in shape:
            count *= dim
        size = count * 4
        header[name] = {
            "dtype": "F32",
            "shape": list(shape),
            "data_offsets": [offset, offset + size],
        }
        offset += size
    blob = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(blob)) + blob)


def _checkpoint(tmp_path, *, state_dim=16, action_dim=16, names=None):
    root = tmp_path / "ckpt"
    root.mkdir()
    (root / "policy_preprocessor.json").write_text(
        json.dumps(
            {"steps": [{"registry_name": "normalizer_processor", "state_file": "norm.safetensors"}]}
        )
    )
    _write_safetensors(
        root / "norm.safetensors",
        {
            "observation.state.q01": (state_dim,),
            "action.q01": (action_dim,),
        },
    )
    config = {
        "action_feature_names": list(names or B3_ACTION_FIELDS),
        "input_features": {"observation.state": {"shape": [32]}},
        "output_features": {"action": {"shape": [32]}},
    }
    (root / "config.json").write_text(json.dumps(config))
    return root


@dataclass
class FakeFeature:
    shape: tuple
    dtype: str = "float32"


class FakeConfig:
    type = "fake"
    action_feature_names = RAW_ACTION_NAMES

    def __init__(self):
        self.input_features = {"observation.state": FakeFeature((32,))}
        self.output_features = {"action": FakeFeature((32,))}
        self.pretrained_path = None
        self.device = None
        self.calls = []

    @classmethod
    def from_pretrained(cls, path, **kwargs):
        config = cls()
        config.calls.append(("from_pretrained", path, kwargs))
        return config


class FakePolicy:
    @classmethod
    def from_pretrained(cls, path, *, config):
        policy = cls()
        policy.calls = [("from_pretrained", path, config.type)]
        return policy

    def to(self, device):
        self.calls.append(("to", device))
        return self

    def eval(self):
        self.calls.append("eval")
        return self


class FakeRunner:
    def __init__(self, policy, preprocessor, postprocessor, **kwargs):
        self.policy = policy
        self.preprocessor = preprocessor
        self.postprocessor = postprocessor
        self.kwargs = kwargs


def _patch(monkeypatch):
    calls = {"processors": None}

    monkeypatch.setattr("lerobot.policies.pretrained.PreTrainedConfig", FakeConfig)
    monkeypatch.setattr("lerobot.policies.get_policy_class", lambda policy_type: FakePolicy)
    monkeypatch.setattr("lerobot.inference.PolicyRunner", FakeRunner)

    def processors(**kwargs):
        calls["processors"] = kwargs
        return "pre", "post"

    monkeypatch.setattr("lerobot.policies.make_pre_post_processors", processors)
    return calls


def test_loader_corrects_features_and_builds_the_runner(tmp_path, monkeypatch):
    from jcheng_learning.inference.jcr_mmr_002_loader import load_jcr_mmr_002_policy_runner

    root = _checkpoint(tmp_path)
    calls = _patch(monkeypatch)
    runner, config = load_jcr_mmr_002_policy_runner(
        root,
        device="cpu",
        camera_streams=("front", "wrist_left"),
        image_size=(48, 64),
        action_interval_s=0.04,
    )
    assert config.input_features["observation.state"].shape == (16,)
    assert config.output_features["action"].shape == (16,)
    assert config.pretrained_path == root.resolve()
    assert config.device == "cpu"
    assert config.calls[0][2] == {"trust_remote_code": False}
    assert runner.policy.calls[0][0] == "from_pretrained"
    assert runner.policy.calls[-1] == "eval"
    assert ("to", "cpu") in runner.policy.calls
    assert runner.preprocessor == "pre" and runner.postprocessor == "post"
    assert calls["processors"]["preprocessor_overrides"]["device_processor"]["device"] == "cpu"
    assert calls["processors"]["preprocessor_overrides"]["rename_observations_processor"] == {
        "rename_map": {}
    }
    assert runner.kwargs["action_interval"] == 0.04
    assert runner.kwargs["action_feature"].names == RAW_ACTION_NAMES
    assert runner.kwargs["features"][0].names == B3_ACTION_FIELDS
    assert all(isinstance(feature, FeatureSpec) for feature in runner.kwargs["features"])
    assert [feature.name for feature in runner.kwargs["features"]] == [
        "observation.state",
        "observation.images.front",
        "observation.images.wrist_left",
    ]
    assert runner.kwargs["features"][1].shape == (48, 64, 3)
    assert runner.kwargs["features"][1].kind == "rgb"


def test_loader_rejects_a_bad_checkpoint_before_loading(tmp_path, monkeypatch):
    from jcheng_learning.inference.jcr_mmr_002_loader import load_jcr_mmr_002_policy_runner

    root = _checkpoint(tmp_path, state_dim=15)
    _patch(monkeypatch)
    monkeypatch.setattr(
        "lerobot.policies.get_policy_class",
        lambda policy_type: pytest.fail("the model must not load"),
    )
    with pytest.raises(ValueError, match="15-D"):
        load_jcr_mmr_002_policy_runner(root)


def test_loader_rejects_a_bad_action_order(tmp_path, monkeypatch):
    from jcheng_learning.inference.jcr_mmr_002_loader import load_jcr_mmr_002_policy_runner

    root = _checkpoint(tmp_path, names=tuple(reversed(B3_ACTION_FIELDS)))
    _patch(monkeypatch)
    monkeypatch.setattr(
        "lerobot.policies.get_policy_class",
        lambda policy_type: pytest.fail("the model must not load"),
    )
    with pytest.raises(ValueError, match="action order"):
        load_jcr_mmr_002_policy_runner(root)


def test_loader_rejects_a_non_positive_interval(tmp_path, monkeypatch):
    from jcheng_learning.inference.jcr_mmr_002_loader import load_jcr_mmr_002_policy_runner

    root = _checkpoint(tmp_path)
    _patch(monkeypatch)
    with pytest.raises(ValueError, match="action_interval_s must be positive"):
        load_jcr_mmr_002_policy_runner(root, action_interval_s=0)
