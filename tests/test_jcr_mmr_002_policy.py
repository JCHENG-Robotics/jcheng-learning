import numpy as np
import pytest

from jcheng_learning.jcr_mmr_002_order import (
    B3_ACTION_FIELDS,
    ECOSYSTEM_ACTION_FIELDS,
    ecosystem_to_b3,
)
from jcheng_learning.lerobot.jcr_mmr_002_policy import (
    ACTION_CHUNK_SCHEMA,
    PolicyFeature,
    bridge_state_vector,
    observation_from_frame,
    policy_features,
)


def bridge_state(*, left=None, right=None, left_gripper=0.5, right_gripper=0.25):
    return {
        "left_arm": {"position": list(left if left is not None else range(1, 8))},
        "right_arm": {"position": list(right if right is not None else range(11, 18))},
        "left_gripper": {"opening": left_gripper},
        "right_gripper": {"opening": right_gripper},
    }


def ecosystem_row():
    return np.arange(16, dtype=np.float32) / 16.0


def test_features_use_the_ecosystem_order():
    features, action = policy_features(("front", "wrist_left"), image_size=(48, 64))
    assert isinstance(features[0], PolicyFeature)
    assert features[0].name == "observation.state"
    assert features[0].shape == (16,)
    assert features[0].names == ECOSYSTEM_ACTION_FIELDS
    assert features[0].semantics.startswith("jcr-mmr-002.joint_position")
    assert [feature.name for feature in features[1:]] == [
        "observation.images.front",
        "observation.images.wrist_left",
    ]
    assert features[1].shape == (48, 64, 3)
    assert features[1].dtype == "uint8"
    assert action.names == ECOSYSTEM_ACTION_FIELDS
    assert action.semantics.startswith("jcr-mmr-002.canonical_joint_target")


def test_features_accept_the_b3_order():
    features, action = policy_features(state_fields=B3_ACTION_FIELDS)
    assert features[0].names == B3_ACTION_FIELDS
    assert action.names == ECOSYSTEM_ACTION_FIELDS


def test_features_reject_mixed_or_short_orders():
    mixed = ECOSYSTEM_ACTION_FIELDS[:15] + ("left_joint1",)
    with pytest.raises(ValueError, match="B3 L7,R7,LG,RG or ecosystem"):
        policy_features(state_fields=mixed)
    with pytest.raises(ValueError, match="B3 L7,R7,LG,RG or ecosystem"):
        policy_features(action_fields=ECOSYSTEM_ACTION_FIELDS[:-1])


def test_features_reject_duplicate_cameras_and_bad_size():
    with pytest.raises(ValueError, match="camera roles must be unique"):
        policy_features(("front", "front"))
    with pytest.raises(ValueError, match="image_size must be positive"):
        policy_features(("front",), image_size=(0, 640))
    with pytest.raises(ValueError, match="camera role must be a non-empty string"):
        policy_features(("",))


def test_bridge_state_vector_is_ecosystem_order():
    vector = bridge_state_vector(bridge_state())
    assert vector.tolist() == [1, 2, 3, 4, 5, 6, 7, 0.5, 11, 12, 13, 14, 15, 16, 17, 0.25]
    assert vector.dtype == np.float32


def test_bridge_state_vector_can_stay_in_b3_order():
    vector = bridge_state_vector(bridge_state(), order="b3")
    assert vector.tolist() == [1, 2, 3, 4, 5, 6, 7, 11, 12, 13, 14, 15, 16, 17, 0.5, 0.25]


def test_bridge_state_vector_rejects_short_or_missing_or_nonfinite():
    with pytest.raises(ValueError, match="7 joints"):
        bridge_state_vector(bridge_state(left=range(1, 7)))
    state = bridge_state()
    del state["right_gripper"]
    with pytest.raises(ValueError, match="missing arm/gripper"):
        bridge_state_vector(state)
    with pytest.raises(ValueError, match="non-finite"):
        bridge_state_vector(bridge_state(left_gripper=float("nan")))
    with pytest.raises(ValueError, match="order must be"):
        bridge_state_vector(bridge_state(), order="native")


def test_observation_from_frame_keeps_roles_and_identity():
    image = np.zeros((6, 8, 3), dtype=np.uint8)
    observation = observation_from_frame(
        np.zeros(16, dtype=np.float32),
        {"front": image, "wrist_left": image},
        "pick the bottle",
        12.5,
        observation_id="obs-7",
    )
    assert set(observation.features) == {
        "observation.state",
        "observation.images.front",
        "observation.images.wrist_left",
    }
    assert observation.features["observation.images.front"].dtype == np.uint8
    assert observation.features["observation.state"].shape == (16,)
    assert observation.task == "pick the bottle"
    assert observation.capture_time == 12.5
    assert observation.observation_id == "obs-7"


def test_observation_from_frame_validates_shape_and_images():
    with pytest.raises(ValueError, match="16 values"):
        observation_from_frame(np.zeros(15), {}, "pick", 0.0)
    with pytest.raises(ValueError, match="non-finite"):
        observation_from_frame(np.full(16, np.nan), {}, "pick", 0.0)
    with pytest.raises(ValueError, match="HWC uint8"):
        observation_from_frame(np.zeros(16), {"front": np.zeros((6, 8), dtype=np.uint8)}, "pick", 0.0)
    with pytest.raises(ValueError, match="HWC uint8"):
        observation_from_frame(np.zeros(16), {"front": np.zeros((6, 8, 3), dtype=np.float32)}, "pick", 0.0)
    with pytest.raises(ValueError, match="capture_time must be finite"):
        observation_from_frame(np.zeros(16), {}, "pick", float("inf"))


def test_action_chunk_is_identical_for_both_field_orders():
    row = ecosystem_row()
    b3_row = np.asarray(ecosystem_to_b3(row), dtype=np.float32)
    common = dict(
        action_interval_s=0.04,
        observation_id=4,
        sequence_id=9,
        session_id=2,
    )
    from jcheng_learning.lerobot.jcr_mmr_002_policy import action_chunk_from_canonical

    ecosystem = action_chunk_from_canonical(np.stack([row, row]), **common)
    b3 = action_chunk_from_canonical(
        np.stack([b3_row, b3_row]), action_fields=B3_ACTION_FIELDS, **common
    )
    assert ecosystem == b3
    assert ecosystem["schema"] == ACTION_CHUNK_SCHEMA
    assert ecosystem["knots"][0]["time_from_start_ms"] == 0
    assert ecosystem["knots"][1]["time_from_start_ms"] == 40
    joints = ecosystem["knots"][0]["dual_arm_joint_position"]
    assert joints[:7] == row[:7].tolist()
    assert joints[7:] == row[8:15].tolist()
    assert ecosystem["knots"][0]["left_gripper"]["opening"] == float(row[7])
    assert ecosystem["knots"][0]["right_gripper"]["opening"] == float(row[15])


def test_action_chunk_clips_grippers_and_accepts_a_single_batch():
    row = np.zeros(16, dtype=np.float32)
    row[7] = 1.5
    row[15] = -0.5
    from jcheng_learning.lerobot.jcr_mmr_002_policy import action_chunk_from_canonical

    chunk = action_chunk_from_canonical(
        row.reshape(1, 1, 16), action_interval_s=0.02, observation_id=0, sequence_id=0
    )
    knot = chunk["knots"][0]
    assert knot["left_gripper"]["opening"] == 1.0
    assert knot["right_gripper"]["opening"] == 0.0


def test_action_chunk_rejects_bad_shapes_intervals_and_values():
    from jcheng_learning.lerobot.jcr_mmr_002_policy import action_chunk_from_canonical

    base = dict(action_interval_s=0.04, observation_id=0, sequence_id=0)
    with pytest.raises(ValueError, match="single policy batch"):
        action_chunk_from_canonical(np.zeros((2, 3, 16)), **base)
    with pytest.raises(ValueError, match=r"expected \(steps, 16\)"):
        action_chunk_from_canonical(np.zeros((3, 15)), **base)
    with pytest.raises(ValueError, match="interval must be positive"):
        action_chunk_from_canonical(np.zeros((3, 16)), **{**base, "action_interval_s": 0})
    bad = np.zeros((3, 16))
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        action_chunk_from_canonical(bad, **base)


def test_action_chunk_policy_metadata_and_optional_fields():
    from jcheng_learning.lerobot.jcr_mmr_002_policy import action_chunk_from_canonical

    row = np.zeros((1, 16), dtype=np.float32)
    with pytest.raises(ValueError, match="policy metadata is missing"):
        action_chunk_from_canonical(
            row,
            action_interval_s=0.04,
            observation_id=0,
            sequence_id=0,
            policy={"policy_id": "jcr-mmr-002"},
        )
    chunk = action_chunk_from_canonical(
        row,
        action_interval_s=0.04,
        observation_id=3,
        sequence_id=4,
        session_id=5,
        client_id=6,
        lease_id=7,
        policy={
            "policy_id": "jcr-mmr-002",
            "checkpoint": "ckpt",
            "processor_version": "v1",
            "action_domain_mask": 12,
        },
        action_domain="joint_position",
        units={"dual_arm_joint_position": "rad", "gripper": "normalized"},
        continuous_refill=True,
    )
    assert chunk["client_id"] == 6
    assert chunk["lease_id"] == 7
    assert chunk["policy"]["action_domain_mask"] == 12
    assert chunk["action_domain"] == "joint_position"
    assert chunk["units"]["gripper"] == "normalized"
    assert chunk["continuous_refill"] is True
    assert chunk["based_on_observation_id"] == 3
    assert chunk["sequence_id"] == 4


def test_features_fit_the_pinned_lerobot_feature_spec():
    pytest.importorskip("lerobot.inference")
    from lerobot.inference import FeatureSpec

    features, action = policy_features(("front",), image_size=(224, 224))
    for feature in (*features, action):
        spec = FeatureSpec(
            name=feature.name,
            shape=feature.shape,
            dtype=feature.dtype,
            kind=feature.kind,
            names=feature.names,
            semantics=feature.semantics,
        )
        assert spec.name == feature.name
        assert tuple(spec.names) == feature.names
