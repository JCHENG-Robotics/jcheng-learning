"""Thin ROS 2 Jazzy node that publishes bounded ``SkillIntent`` proposals.

The node assembles a measured state and two camera frames, delegates the
decision to the ROS-free ``jcheng_learning.inference`` core and publishes one
proposal per timer tick. It holds no lease, calls no motion service and opens
no device; the system layer applies the lease, deadman, limits and stop latch.
"""

from __future__ import annotations

import io
import sys
import uuid
from typing import Any

import rclpy
from builtin_interfaces.msg import Time
from jcheng_interfaces.msg import ContractVersion, RobotState, SkillIntent
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
)
from sensor_msgs.msg import CompressedImage

from jcheng_learning.errors import InferenceRefused
from jcheng_learning.inference import (
    InferenceCore,
    InferenceSettings,
    ModelArtifact,
    build_skill_intent,
)
from jcheng_learning.inference.models import INVALID_INTENT, PROFILE_INCOMPLETE
from jcheng_learning.profiles import Profile, load_profile
from jcheng_learning.version import CONTRACT_HASH

from .observation import make_observation, oldest_stamp_ns, state_vector

# The contract semantic version is informational; the hash is authoritative.
CONTRACT_MAJOR = 0
CONTRACT_MINOR = 1
CONTRACT_PATCH = 0
INTENT_TOPIC = "/jcheng/intent/skill"


def _stamp_ns(stamp: Any) -> int:
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def _decode_image(message: CompressedImage) -> Any:
    from PIL import Image

    return Image.open(io.BytesIO(bytes(message.data))).convert("RGB")


class InferenceNode(Node):
    """Publish SkillIntent proposals; refuse everything else."""

    def __init__(
        self,
        *,
        profile: Profile | None = None,
        artifact: ModelArtifact | None = None,
        policy: Any | None = None,
        settings: InferenceSettings | None = None,
        state_topic: str | None = None,
        top_topic: str | None = None,
        wrist_topic: str | None = None,
        model_id: str | None = None,
        chain_id: str | None = None,
        source: str | None = None,
    ) -> None:
        super().__init__("jcheng_learning_inference")
        self._checkpoint = str(self.declare_parameter("checkpoint", "").value)
        self._expected_sha256 = str(
            self.declare_parameter("expected_model_sha256", "").value
        )
        profile_id = str(self.declare_parameter("profile_id", "piper_x").value)
        device = str(self.declare_parameter("device", "cuda").value)
        task = str(self.declare_parameter("task", "").value)
        fps = float(self.declare_parameter("fps", 30.0).value)
        observation_age_max_ms = float(
            self.declare_parameter("observation_age_max_ms", 250.0).value
        )
        max_rate_hz = float(self.declare_parameter("max_rate_hz", 5.0).value)
        max_step_rad = float(
            self.declare_parameter("max_step_rad", 0.1).value
        )
        max_gripper_step_m = float(
            self.declare_parameter("max_gripper_step_m", 0.01).value
        )
        state_topic = state_topic or str(
            self.declare_parameter(
                "state_topic", "/jcheng/telemetry/state"
            ).value
        )
        top_topic = top_topic or str(
            self.declare_parameter(
                "top_topic", "/perception/uplink/top/image_compressed"
            ).value
        )
        wrist_topic = wrist_topic or str(
            self.declare_parameter(
                "wrist_topic",
                "/perception/uplink/left_wrist/image_compressed",
            ).value
        )
        model_id = (
            model_id
            if model_id is not None
            else str(self.declare_parameter("model_id", "").value)
        )
        chain_id = (
            chain_id if chain_id is not None else str(self.declare_parameter("chain_id", "").value)
        )
        source = (
            source if source is not None else str(self.declare_parameter("source", "jcheng-learning").value)
        )

        if profile is None:
            profile = load_profile(profile_id)
        if artifact is None:
            artifact = ModelArtifact.open(self._checkpoint, self._expected_sha256)
        if policy is None:
            from .adapter import SmolVLAAdapter

            policy = SmolVLAAdapter(artifact.path, device=device, task=task)
        if settings is None:
            settings = InferenceSettings(
                max_observation_age_ms=observation_age_max_ms,
                max_rate_hz=max_rate_hz,
                max_step_rad=max_step_rad,
                max_gripper_step_m=max_gripper_step_m,
                expected_chunk_size=int(policy.chunk_size),
                fps=fps,
            )
        if not model_id:
            raise InferenceRefused(INVALID_INTENT, "model_id is required")
        if not profile.has_gripper or profile.gripper is None:
            raise InferenceRefused(
                PROFILE_INCOMPLETE, "the profile has no gripper"
            )

        self.profile = profile
        self.settings = settings
        self.model_id = model_id
        self.chain_id = str(chain_id)
        self.source = str(source)
        self.core = InferenceCore(
            profile=profile,
            artifact=artifact,
            policy=policy,
            settings=settings,
        )

        qos = QoSProfile(
            depth=1,
            history=HistoryPolicy.KEEP_LAST,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        self._publisher = self.create_publisher(SkillIntent, INTENT_TOPIC, qos)
        self.create_subscription(
            RobotState, state_topic, self._on_state, qos
        )
        self.create_subscription(
            CompressedImage, top_topic, self._on_top, qos
        )
        self.create_subscription(
            CompressedImage, wrist_topic, self._on_wrist, qos
        )
        self._state: RobotState | None = None
        self._top: CompressedImage | None = None
        self._wrist: CompressedImage | None = None
        self._seq = 0
        # Slightly slower than the cap so timer jitter cannot trip the core rate.
        self._timer = self.create_timer(
            1.05 / float(settings.max_rate_hz), self._tick
        )

    # ---- subscriptions -------------------------------------------------

    def _on_state(self, message: RobotState) -> None:
        self._state = message

    def _on_top(self, message: CompressedImage) -> None:
        self._top = message

    def _on_wrist(self, message: CompressedImage) -> None:
        self._wrist = message

    # ---- timer ---------------------------------------------------------

    def _tick(self) -> None:
        state = self._state
        top = self._top
        wrist = self._wrist
        if state is None or top is None or wrist is None:
            return
        if not state.fresh:
            return

        now_ns = int(self.get_clock().now().nanoseconds)
        try:
            stamp_ns = oldest_stamp_ns(
                [
                    _stamp_ns(state.header.stamp),
                    _stamp_ns(top.header.stamp),
                    _stamp_ns(wrist.header.stamp),
                ]
            )
            vector = state_vector(
                self.profile,
                state.joint_names,
                state.positions,
                state.gripper_position,
            )
            images = {"top": _decode_image(top), "left_wrist": _decode_image(wrist)}
        except InferenceRefused as exc:
            self.get_logger().warning(
                f"observation refused: {exc}", throttle_duration_sec=2.0
            )
            return
        except Exception as exc:  # decode failure is external data
            self.get_logger().warning(
                f"observation decode failed: {type(exc).__name__}: {exc}",
                throttle_duration_sec=2.0,
            )
            return

        observation = make_observation(
            state=vector,
            stamp_ns=stamp_ns,
            truth=state.truth,
            images=images,
        )
        try:
            proposal = self.core.propose(observation, now_ns=now_ns)
        except InferenceRefused as exc:
            self.get_logger().warning(
                f"intent refused: {exc}", throttle_duration_sec=2.0
            )
            return

        try:
            body = build_skill_intent(
                proposal,
                intent_id=str(uuid.uuid4()),
                seq=self._seq,
                source=self.source,
                model_id=self.model_id,
                profile_hash=state.profile_hash,
                gripper_name=self.profile.gripper.name,
                observation_age_max_ms=int(
                    round(self.settings.max_observation_age_ms)
                ),
                chain_id=self.chain_id,
            )
        except InferenceRefused as exc:
            self.get_logger().warning(
                f"intent body refused: {exc}", throttle_duration_sec=2.0
            )
            return

        message = SkillIntent()
        message.header.stamp = self.get_clock().now().to_msg()
        message.header.frame_id = state.header.frame_id or "base_link"
        message.seq = int(body["seq"])
        message.intent_id = str(body["intent_id"])
        message.idempotency_key = str(body["idempotency_key"])
        message.source = str(body["source"])
        message.contract = ContractVersion(
            major=CONTRACT_MAJOR,
            minor=CONTRACT_MINOR,
            patch=CONTRACT_PATCH,
            contract_hash=CONTRACT_HASH,
        )
        message.model_id = str(body["model_id"])
        message.model_sha256 = str(body["model_sha256"])
        message.profile_id = str(body["profile_id"])
        message.profile_version = str(body["profile_version"])
        message.profile_hash = str(body["profile_hash"])
        message.observation_stamp = Time(
            sec=int(body["observation_stamp"]["sec"]),
            nanosec=int(body["observation_stamp"]["nanosec"]),
        )
        message.observation_age_max_ms = int(body["observation_age_max_ms"])
        message.chain_id = str(body["chain_id"])
        message.joint_names = [str(name) for name in body["joint_names"]]
        message.steps = int(body["steps"])
        message.positions = [float(value) for value in body["positions"]]
        message.gripper_positions = [
            float(value) for value in body["gripper_positions"]
        ]
        message.gripper_unit = str(body["gripper_unit"])
        message.step_interval_s = float(body["step_interval_s"])
        message.max_velocity_rad_s = float(body["max_velocity_rad_s"])
        message.duration_s = float(body["duration_s"])
        message.require_measured_state = bool(body["require_measured_state"])
        self._publisher.publish(message)
        self._seq += 1
        self.get_logger().info(
            f"published SkillIntent seq={message.seq} steps={message.steps}",
            throttle_duration_sec=5.0,
        )


def main(args: list[str] | None = None) -> int:
    rclpy.init(args=args)
    node: InferenceNode | None = None
    try:
        node = InferenceNode()
        rclpy.spin(node)
    except InferenceRefused as exc:
        print(f"inference node refused to start: {exc}", file=sys.stderr)
        return 1
    except ImportError as exc:
        print(f"inference node dependency missing: {exc}", file=sys.stderr)
        return 1
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


__all__ = ["InferenceNode", "main"]
