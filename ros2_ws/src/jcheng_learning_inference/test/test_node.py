from __future__ import annotations

import io
import time

import pytest
import rclpy
from builtin_interfaces.msg import Time
from jcheng_interfaces.msg import RobotState, SkillIntent
from PIL import Image
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
)
from sensor_msgs.msg import CompressedImage

from jcheng_learning.errors import InferenceRefused
from jcheng_learning.inference import InferenceSettings, ModelArtifact
from jcheng_learning.io.hashing import file_sha256
from jcheng_learning.profiles import load_profile
from jcheng_learning_inference.node import InferenceNode
from jcheng_learning_inference.observation import oldest_stamp_ns, state_vector

STATE = (0.0, 1.0, -1.0, 0.0, 0.0, 0.0)
GRIPPER = 0.05


class FakePolicy:
    action_dim = 7
    chunk_size = 50

    def predict_chunk(self, observation):
        state = observation.state
        return [
            [state[dim] + (0.001 * step if dim < 6 else 0.0) for dim in range(7)]
            for step in range(50)
        ]


def _png() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), (0, 0, 0)).save(buffer, format="PNG")
    return buffer.getvalue()


def _qos() -> QoSProfile:
    return QoSProfile(
        depth=1,
        history=HistoryPolicy.KEEP_LAST,
        reliability=ReliabilityPolicy.BEST_EFFORT,
        durability=DurabilityPolicy.VOLATILE,
    )


def _artifact(tmp_path):
    weights = tmp_path / "pretrained_model" / "model.safetensors"
    weights.parent.mkdir()
    weights.write_bytes(b"weights")
    return ModelArtifact.open(weights.parent, "sha256:" + file_sha256(weights))


def test_node_publishes_a_bounded_intent(tmp_path):
    rclpy.init()
    node = None
    try:
        node = InferenceNode(
            profile=load_profile("piper_x"),
            artifact=_artifact(tmp_path),
            policy=FakePolicy(),
            settings=InferenceSettings(
                max_rate_hz=5.0, expected_chunk_size=50, fps=30.0
            ),
            state_topic="/test/state",
            top_topic="/test/top",
            wrist_topic="/test/wrist",
            model_id="m2-formal-piper-x-v1",
            chain_id="",
            source="jcheng-learning",
        )
        state_pub = node.create_publisher(RobotState, "/test/state", _qos())
        top_pub = node.create_publisher(CompressedImage, "/test/top", _qos())
        wrist_pub = node.create_publisher(
            CompressedImage, "/test/wrist", _qos()
        )
        received = []
        node.create_subscription(
            SkillIntent,
            "/jcheng/intent/skill",
            lambda message: received.append(message),
            _qos(),
        )
        png = _png()

        def publish() -> None:
            now: Time = node.get_clock().now().to_msg()
            state = RobotState()
            state.header.stamp = now
            state.header.frame_id = "base_link"
            state.seq += 1
            state.source = "test"
            state.fresh = True
            state.joint_names = [f"joint{index}" for index in range(1, 7)]
            state.positions = list(STATE)
            state.gripper_position = GRIPPER
            state.profile_hash = "sha256:" + "c" * 64
            state.truth = "measured"
            state.verification = "bus"
            state_pub.publish(state)
            for publisher in (top_pub, wrist_pub):
                image = CompressedImage()
                image.header.stamp = now
                image.header.frame_id = "base_link"
                image.format = "png"
                image.data = png
                publisher.publish(image)

        node.create_timer(0.05, publish)
        deadline = time.time() + 2.0
        while time.time() < deadline and not received:
            rclpy.spin_once(node, timeout_sec=0.05)
        assert received, "no SkillIntent was published"
        message = received[0]
        assert message.steps == 50
        assert len(message.positions) == 300
        assert len(message.gripper_positions) == 50
        assert message.gripper_unit == "m"
        assert message.model_id == "m2-formal-piper-x-v1"
        assert message.model_sha256.startswith("sha256:")
        assert message.profile_hash == "sha256:" + "c" * 64
        assert message.contract.contract_hash.startswith("sha256:")
        assert message.observation_stamp.sec > 0
        assert message.seq == 0
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_state_vector_uses_the_profile_order():
    profile = load_profile("piper_x")
    vector = state_vector(
        profile,
        ["joint3", "joint1", "joint6", "joint2", "joint5", "joint4"],
        [-1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        0.05,
    )
    assert vector == (0.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.05)


def test_state_vector_rejects_a_missing_joint():
    profile = load_profile("piper_x")
    with pytest.raises(InferenceRefused):
        state_vector(profile, ["joint1"], [0.0], 0.05)


def test_oldest_stamp_is_the_minimum():
    assert oldest_stamp_ns([30, 10, 20]) == 10
    with pytest.raises(InferenceRefused):
        oldest_stamp_ns([0, 10])
