from __future__ import annotations

import io
import threading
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
from jcheng_learning_inference.node import InferenceNode, build_executor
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


class BlockingPolicy(FakePolicy):
    """Hold ``predict_chunk`` until the test releases it."""

    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()
        self._lock = threading.Lock()
        self.calls = 0

    def predict_chunk(self, observation):
        with self._lock:
            self.calls += 1
        self.started.set()
        if not self.release.wait(10.0):
            raise AssertionError("the test never released the blocking policy")
        return super().predict_chunk(observation)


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


# ---- executor concurrency -------------------------------------------------


def _state_message(node: InferenceNode, seq: int) -> RobotState:
    state = RobotState()
    state.header.stamp = node.get_clock().now().to_msg()
    state.header.frame_id = "base_link"
    state.seq = seq
    state.source = "test"
    state.fresh = True
    state.joint_names = [f"joint{index}" for index in range(1, 7)]
    state.positions = list(STATE)
    state.gripper_position = GRIPPER
    state.profile_hash = "sha256:" + "c" * 64
    state.truth = "measured"
    state.verification = "bus"
    return state


def _image_message(node: InferenceNode, png: bytes) -> CompressedImage:
    image = CompressedImage()
    image.header.stamp = node.get_clock().now().to_msg()
    image.header.frame_id = "base_link"
    image.format = "png"
    image.data = png
    return image


def _publish_observation(node, publishers, png: bytes, seq: int) -> None:
    state_pub, top_pub, wrist_pub = publishers
    state_pub.publish(_state_message(node, seq))
    for publisher in (top_pub, wrist_pub):
        publisher.publish(_image_message(node, png))


def test_subscriptions_keep_running_while_inference_blocks(tmp_path):
    """The tick must not starve the observation callbacks.

    This is the closed-loop failure mode: a single-threaded executor spends
    0.3-0.8 s inside the policy, the cached frames age past the observation
    bound and the node refuses to propose.
    """
    policy = BlockingPolicy()
    rclpy.init()
    node = None
    executor = None
    spin_thread = None
    try:
        node = InferenceNode(
            profile=load_profile("piper_x"),
            artifact=_artifact(tmp_path),
            policy=policy,
            settings=InferenceSettings(
                max_rate_hz=20.0,
                expected_chunk_size=50,
                fps=30.0,
                max_observation_age_ms=500.0,
            ),
            state_topic="/test/state",
            top_topic="/test/top",
            wrist_topic="/test/wrist",
            model_id="m2-formal-piper-x-v1",
            chain_id="",
            source="jcheng-learning",
        )
        publishers = (
            node.create_publisher(RobotState, "/test/state", _qos()),
            node.create_publisher(CompressedImage, "/test/top", _qos()),
            node.create_publisher(CompressedImage, "/test/wrist", _qos()),
        )
        executor = build_executor(node)
        spin_thread = threading.Thread(target=executor.spin, daemon=True)
        spin_thread.start()
        png = _png()
        _publish_observation(node, publishers, png, 1)
        assert policy.started.wait(5.0), "the tick never reached the policy"

        # The policy is blocked. A newer state must still be delivered while
        # the inference occupies the other executor thread.
        _publish_observation(node, publishers, png, 2)
        deadline = time.time() + 5.0
        latest = node._latest()[0]
        while time.time() < deadline:
            latest = node._latest()[0]
            if latest is not None and latest.seq == 2:
                break
            time.sleep(0.01)
        assert latest is not None and latest.seq == 2, (
            "state subscriptions were starved during inference"
        )

        policy.release.set()
        deadline = time.time() + 5.0
        while time.time() < deadline and node._seq == 0:
            time.sleep(0.01)
        assert node._seq >= 1, "the released tick published no intent"
    finally:
        policy.release.set()
        if executor is not None:
            executor.shutdown()
        if spin_thread is not None:
            spin_thread.join(5.0)
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()


def test_tick_callbacks_are_serialized(tmp_path):
    """A second tick returns while the first inference is still running."""
    policy = BlockingPolicy()
    rclpy.init()
    node = None
    first = None
    errors: list[BaseException] = []
    try:
        node = InferenceNode(
            profile=load_profile("piper_x"),
            artifact=_artifact(tmp_path),
            policy=policy,
            settings=InferenceSettings(
                max_rate_hz=50.0,
                expected_chunk_size=50,
                fps=30.0,
                max_observation_age_ms=1000.0,
            ),
            state_topic="/test/state",
            top_topic="/test/top",
            wrist_topic="/test/wrist",
            model_id="m2-formal-piper-x-v1",
            chain_id="",
            source="jcheng-learning",
        )
        node._on_state(_state_message(node, 1))
        png = _png()
        node._on_top(_image_message(node, png))
        node._on_wrist(_image_message(node, png))

        def run() -> None:
            try:
                node._tick()
            except BaseException as exc:  # noqa: BLE001 - reported below
                errors.append(exc)

        first = threading.Thread(target=run, daemon=True)
        first.start()
        assert policy.started.wait(5.0), "the first tick never reached the policy"

        # A second tick must not enter the policy while the first is blocked.
        second = threading.Thread(target=run, daemon=True)
        second.start()
        second.join(2.0)
        assert not second.is_alive(), "the second tick blocked instead of skipping"
        assert policy.calls == 1, "two inference ticks ran concurrently"
        assert errors == []

        policy.release.set()
        first.join(5.0)
        assert not first.is_alive()
        assert errors == []
        assert node._seq == 1
    finally:
        policy.release.set()
        if first is not None:
            first.join(5.0)
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()


def test_inference_in_flight_during_shutdown_drops_the_intent(tmp_path):
    """SIGINT while the model runs must not publish on a dead context."""
    policy = BlockingPolicy()
    rclpy.init()
    node = None
    thread = None
    errors: list[BaseException] = []
    try:
        node = InferenceNode(
            profile=load_profile("piper_x"),
            artifact=_artifact(tmp_path),
            policy=policy,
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
        # Seed the cache directly; one tick is enough for this case.
        node._on_state(_state_message(node, 1))
        png = _png()
        node._on_top(_image_message(node, png))
        node._on_wrist(_image_message(node, png))

        def run() -> None:
            try:
                node._tick()
            except BaseException as exc:  # noqa: BLE001 - reported below
                errors.append(exc)

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        assert policy.started.wait(5.0), "the tick never reached the policy"

        rclpy.shutdown()
        policy.release.set()
        thread.join(5.0)
        assert not thread.is_alive()
        assert errors == []
        assert node._seq == 0, "an intent was published after shutdown"
    finally:
        policy.release.set()
        if node is not None:
            try:
                node.destroy_node()
            except Exception:
                pass
        rclpy.try_shutdown()
