import json
import struct

import pytest

from jcheng_learning.inference.jcr_mmr_002_checkpoint import validate_jcr_mmr_002_checkpoint
from jcheng_learning.jcr_mmr_002_order import B3_ACTION_FIELDS, ECOSYSTEM_ACTION_FIELDS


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


def _checkpoint(tmp_path, *, state_dim=16, action_dim=16, names=None, config=None, steps=None):
    root = tmp_path / "ckpt"
    root.mkdir()
    (root / "policy_preprocessor.json").write_text(
        json.dumps(
            steps
            if steps is not None
            else {"steps": [{"registry_name": "normalizer_processor", "state_file": "norm.safetensors"}]}
        )
    )
    _write_safetensors(
        root / "norm.safetensors",
        {
            "observation.state.q01": (state_dim,),
            "action.q01": (action_dim,),
        },
    )
    if config is None:
        config = {
            "action_feature_names": list(names or B3_ACTION_FIELDS),
            "input_features": {"observation.state": {"shape": [32]}},
            "output_features": {"action": {"shape": [32]}},
        }
    (root / "config.json").write_text(json.dumps(config))
    return root


def test_valid_checkpoint_and_in_memory_correction(tmp_path):
    report = validate_jcr_mmr_002_checkpoint(_checkpoint(tmp_path))
    assert report.state_dim == 16
    assert report.action_dim == 16
    assert report.action_names_b3 == B3_ACTION_FIELDS
    assert report.action_names_ecosystem == ECOSYSTEM_ACTION_FIELDS
    assert report.feature_shapes_need_correction is True


def test_wrong_normalizer_dimension_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="16-D"):
        validate_jcr_mmr_002_checkpoint(_checkpoint(tmp_path, state_dim=32))


def test_wrong_action_order_is_rejected(tmp_path):
    names = (
        [f"teleop_arm.left_arm_joint_{i}" for i in range(1, 8)]
        + ["teleop_gripper.left_gripper", "teleop_gripper.right_gripper"]
        + [f"teleop_arm.right_arm_joint_{i}" for i in range(1, 8)]
    )
    with pytest.raises(ValueError, match="L7,R7,LG,RG"):
        validate_jcr_mmr_002_checkpoint(_checkpoint(tmp_path, names=names))


def test_missing_normalizer_step_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="normalizer"):
        validate_jcr_mmr_002_checkpoint(_checkpoint(tmp_path, steps={"steps": []}))


def test_state_file_traversal_is_rejected(tmp_path):
    steps = {
        "steps": [
            {
                "registry_name": "normalizer_processor",
                "state_file": "../norm.safetensors",
            }
        ]
    }
    with pytest.raises(ValueError, match="escapes"):
        validate_jcr_mmr_002_checkpoint(_checkpoint(tmp_path, steps=steps))


def test_missing_action_names_is_rejected(tmp_path):
    config = {"input_features": {}, "output_features": {}}
    with pytest.raises(ValueError, match="action_feature_names"):
        validate_jcr_mmr_002_checkpoint(_checkpoint(tmp_path, config=config))


def test_nested_policy_action_names_are_accepted(tmp_path):
    config = {
        "policy": {"action_feature_names": list(B3_ACTION_FIELDS)},
        "input_features": {"observation.state": {"shape": [16]}},
        "output_features": {"action": {"shape": [16]}},
    }
    report = validate_jcr_mmr_002_checkpoint(_checkpoint(tmp_path, config=config))
    assert report.action_names_b3 == B3_ACTION_FIELDS
    assert report.feature_shapes_need_correction is False
