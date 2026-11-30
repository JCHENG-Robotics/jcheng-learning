"""Thin ROS 2 Jazzy node that publishes bounded ``SkillIntent`` proposals.

The node assembles a measured state and two camera frames, delegates the
decision to the ROS-free ``jcheng_learning.inference`` core and publishes one
proposal per timer tick. It holds no lease, calls no motion service and opens
no device; the system layer applies the lease, deadman, limits and stop latch.
"""

from __future__ import annotations

import io
import sys
import threading
import uuid
from typing import Any

import rclpy
from builtin_interfaces.msg import Time
from jcheng_interfaces.msg import ContractVersion, RobotState, SkillIntent
from rclpy._rclpy_pybind11 import RCLError  # no public rclpy alias
from rclpy.callback_groups import (
    MutuallyExclusiveCallbackGroup,
    ReentrantCallbackGroup,
)
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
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
# One thread for the inference tick and one for the subscriptions. The model
# call blocks for 0.3-0.8 s on the operator GPU; sharing a single thread
# starves the observation callbacks and the next tick sees a stale cache.
EXECUTOR_THREADS = 2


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
        # Subscriptions and the inference tick live in separate callback
        # groups so a multi-threaded executor can keep draining observations
        # while the policy runs. The tick group is reentrant on purpose: a
        # mutually exclusive timer stays "ready" while its group is busy, so
        # the other executor thread spins on the wait set and starves the
        # inference thread. The non-blocking lock below is the serialization
        # point; a timer that fires during an inference returns immediately.
        self._observation_group = MutuallyExclusiveCallbackGroup()
        self._tick_group = ReentrantCallbackGroup()
        self._cache_lock = threading.Lock()
        self._tick_lock = threading.Lock()
        self._state: RobotState | None = None
        self._top: CompressedImage | None = None
        self._wrist: CompressedImage | None = None
        self._publisher = self.create_publisher(SkillIntent, INTENT_TOPIC, qos)
        self.create_subscription(
            RobotState,
            state_topic,
            self._on_state,
            qos,
            callback_group=self._observation_group,
        )
        self.create_subscription(
            CompressedImage,
            top_topic,
            self._on_top,
            qos,
            callback_group=self._observation_group,
        )
        self.create_subscription(
            CompressedImage,
            wrist_topic,
            self._on_wrist,
            qos,
            callback_group=self._observation_group,
        )
        self._seq = 0
        # Slightly slower than the cap so timer jitter cannot trip the core rate.
        self._timer = self.create_timer(
            1.05 / float(settings.max_rate_hz),
            self._tick,
            callback_group=self._tick_group,
        )

    # ---- subscriptions -------------------------------------------------

    def _on_state(self, message: RobotState) -> None:
        with self._cache_lock:
            self._state = message

    def _on_top(self, message: CompressedImage) -> None:
        with self._cache_lock:
            self._top = message

    def _on_wrist(self, message: CompressedImage) -> None:
        with self._cache_lock:
            self._wrist = message

    def _latest(
        self,
    ) -> tuple[RobotState | None, CompressedImage | None, CompressedImage | None]:
        """Return one consistent snapshot of the three cached messages."""
        with self._cache_lock:
            return self._state, self._top, self._wrist

    # ---- logging -------------------------------------------------------

    def _warn(self, message: str) -> None:
        """Log only while the context is valid; rosout dies with it."""
        if rclpy.ok(context=self.context):
            self.get_logger().warning(message, throttle_duration_sec=2.0)

    # ---- timer ---------------------------------------------------------

    def _tick(self) -> None:
        # The lock is the serialization point: a timer that fires during an
        # inference skips this tick instead of running a second policy.
        if not self._tick_lock.acquire(blocking=False):
            return
        try:
            self._tick_once()
        finally:
            self._tick_lock.release()

    def _tick_once(self) -> None:
        if not rclpy.ok(context=self.context):
            # An external shutdown (SIGINT/SIGTERM) invalidates the context.
            # Do not start an inference or touch the publisher afterwards.
            return
        state, top, wrist = self._latest()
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
            self._warn(f"observation refused: {exc}")
            return
        except Exception as exc:  # decode failure is external data
            self._warn(f"observation decode failed: {type(exc).__name__}: {exc}")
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
            self._warn(f"intent refused: {exc}")
            return

        # The inference above can take most of a second. A shutdown received
        # meanwhile must not turn into a publish on an invalid context; the
        # intent is dropped and the system deadman stays the only stop path.
        if not rclpy.ok(context=self.context):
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
            self._warn(f"intent body refused: {exc}")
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
        try:
            self._publisher.publish(message)
        except RCLError as exc:  # shutdown between the check and the write
            self._warn(f"intent publish dropped: {exc}")
            return
        self._seq += 1
        if rclpy.ok(context=self.context):
            self.get_logger().info(
                f"published SkillIntent seq={message.seq} steps={message.steps}",
                throttle_duration_sec=5.0,
            )


def build_executor(node: Node) -> MultiThreadedExecutor:
    """Build the executor shared by ``main`` and the concurrency tests.

    Two threads are enough: one owns the long inference tick and the other
    keeps the observation subscriptions drained while the model runs.
    """
    executor = MultiThreadedExecutor(
        num_threads=EXECUTOR_THREADS, context=node.context
    )
    executor.add_node(node)
    return executor


def main(args: list[str] | None = None) -> int:
    rclpy.init(args=args)
    node: InferenceNode | None = None
    executor: MultiThreadedExecutor | None = None
    try:
        node = InferenceNode()
        executor = build_executor(node)
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        # SIGINT/SIGTERM during inference is a normal operator stop.
        pass
    except InferenceRefused as exc:
        print(f"inference node refused to start: {exc}", file=sys.stderr)
        return 1
    except ImportError as exc:
        print(f"inference node dependency missing: {exc}", file=sys.stderr)
        return 1
    finally:
        if executor is not None:
            try:
                # Wait for an in-flight tick before destroying its node; the
                # shutdown path must never mask the original failure.
                executor.shutdown()
            except Exception:
                pass
        if node is not None:
            try:
                node.destroy_node()
            except Exception:
                pass
        rclpy.try_shutdown()
    return 0


__all__ = ["InferenceNode", "build_executor", "main"]
