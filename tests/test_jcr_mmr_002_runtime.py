import time

import numpy as np
import pytest
from jcr_mmr_002_fake_bridge import FakeBridgeState, FakeJcrMmr002Bridge, fake_observation

from jcheng_learning.jcr_mmr_002_order import B3_ACTION_FIELDS
from jcheng_learning.lerobot.jcr_mmr_002_bridge import JcrMmr002BridgeClient, JcrMmr002BridgeError
from jcheng_learning.lerobot.jcr_mmr_002_runtime import (
    JcrMmr002ActionRejected,
    JcrMmr002Faulted,
    JcrMmr002InferenceTimeout,
    JcrMmr002LeaseError,
    JcrMmr002NotReady,
    JcrMmr002ObservationError,
    JcrMmr002PolicyIdentity,
    JcrMmr002PolicyOutputError,
    JcrMmr002RuntimeError,
    JcrMmr002SafetyStop,
    JcrMmr002VlaController,
)

IDENTITY = JcrMmr002PolicyIdentity("jcr-mmr-002-test", "ckpt", "processor-v1")
CAMERAS = {
    "base_0_rgb": "front",
    "left_wrist_0_rgb": "wrist_left",
    "right_wrist_0_rgb": "wrist_right",
}
IMAGE_SIZE = (8, 8)


def media_fetcher(media):
    assert media["sensor_id"] in CAMERAS
    return np.zeros((IMAGE_SIZE[0], IMAGE_SIZE[1], 3), dtype=np.uint8)


class Predictor:
    def __init__(self, actions=None, *, delay=0.0, error=None):
        self.actions = np.zeros((2, 16), dtype=np.float32) if actions is None else actions
        self.delay = delay
        self.error = error
        self.seen = []

    def predict(self, observation):
        self.seen.append(observation)
        if self.delay:
            time.sleep(self.delay)
        if self.error is not None:
            raise self.error
        return self.actions


class Metrics:
    def __init__(self):
        self.samples = []
        self.failures = []
        self.not_ready = 0

    def record(self, sample):
        self.samples.append(sample)

    def record_failure(self, stage):
        self.failures.append(stage)

    def record_not_ready(self):
        self.not_ready += 1


@pytest.fixture
def bridge():
    with FakeJcrMmr002Bridge() as fake:
        yield fake


@pytest.fixture
def factory(bridge):
    controllers = []

    def make(*, predictor=None, metrics=None, **kwargs):
        client = JcrMmr002BridgeClient(bridge.path, timeout_s=5)
        controller = JcrMmr002VlaController(
            client,
            predictor or Predictor(),
            media_fetcher,
            IDENTITY,
            camera_map=CAMERAS,
            image_size=IMAGE_SIZE,
            metrics=metrics,
            **kwargs,
        )
        controller.connect()
        controllers.append(controller)
        return controller

    yield make
    for controller in controllers:
        controller.disconnect(close_client=True)


# -- bridge client ------------------------------------------------------


def test_client_handshake_capabilities_and_close(bridge):
    client = JcrMmr002BridgeClient(bridge.path, timeout_s=5)
    client.connect()
    hello = client.handshake(client_name="tests", source="VLA", role="VLA_POLICY", lease_bound=True)
    assert hello["schema_version"] == "ercs.crosslayer.v1"
    capabilities = client.call("jcr-mmr-002.capabilities")
    assert capabilities["capabilities"]["enabled_domain_mask"] == 60
    assert capabilities["capabilities"]["hardware_domain_mask"] == 0
    assert bridge.state.hello == {
        "schema_version": "ercs.crosslayer.v1",
        "client_name": "tests",
        "source": "VLA",
        "role": "VLA_POLICY",
        "lease_bound": True,
    }
    client.close()
    assert not client.connected


def test_client_reports_bridge_error_codes(bridge):
    client = JcrMmr002BridgeClient(bridge.path, timeout_s=5)
    client.connect()
    with pytest.raises(JcrMmr002BridgeError) as caught:
        client.call("jcr-mmr-002.lease.renew", {"lease_id": 999})
    assert caught.value.code == "LEASE_INVALID"
    client.close()


def test_fake_bridge_rejects_invalid_hello_identity(bridge):
    client = JcrMmr002BridgeClient(bridge.path, timeout_s=5)
    client.connect()
    with pytest.raises(JcrMmr002BridgeError) as caught:
        client.handshake(client_name="bad", source="jcheng-learning", lease_bound=True)
    assert caught.value.code == "INVALID_REQUEST"
    client.close()

    client = JcrMmr002BridgeClient(bridge.path, timeout_s=5)
    client.connect()
    with pytest.raises(JcrMmr002BridgeError) as caught:
        client.handshake(client_name="bad", source="VLA", lease_bound=False)
    assert caught.value.code == "INVALID_REQUEST"
    client.close()


def test_controller_rejects_an_invalid_configured_source(bridge):
    client = JcrMmr002BridgeClient(bridge.path, timeout_s=5)
    controller = JcrMmr002VlaController(
        client,
        Predictor(),
        media_fetcher,
        IDENTITY,
        camera_map=CAMERAS,
        image_size=IMAGE_SIZE,
        source="jcheng-learning",
    )
    with pytest.raises(JcrMmr002BridgeError) as caught:
        controller.connect()
    assert caught.value.code == "INVALID_REQUEST"
    controller.disconnect(close_client=True)


def test_client_rejects_a_mismatched_response_id(bridge):
    bridge.state.bad_response_id = True
    client = JcrMmr002BridgeClient(bridge.path, timeout_s=5)
    client.connect()
    with pytest.raises(JcrMmr002BridgeError) as caught:
        client.call("jcr-mmr-002.capabilities")
    assert caught.value.code == "PROTOCOL_ERROR"
    client.close()


def test_client_wraps_connect_failure(tmp_path):
    client = JcrMmr002BridgeClient(str(tmp_path / "missing.sock"), timeout_s=1)
    with pytest.raises(JcrMmr002BridgeError) as caught:
        client.connect()
    assert caught.value.code == "DISCONNECTED"


# -- lifecycle ----------------------------------------------------------


def test_connect_acquires_lease_and_session_and_disconnect_releases(factory, bridge):
    controller = factory()
    assert controller.connected
    assert controller.session_id == 7
    assert controller.lease_id == 100
    assert controller.client_id == 3
    assert bridge.state.calls[0][0] == "jcr-mmr-002.bridge.hello"
    assert bridge.state.hello["source"] == "VLA"
    assert bridge.state.hello["role"] == "VLA_POLICY"
    assert bridge.state.hello["lease_bound"] is True
    assert [method for method, _ in bridge.state.calls[:4]] == [
        "jcr-mmr-002.bridge.hello",
        "jcr-mmr-002.capabilities",
        "jcr-mmr-002.lease.acquire",
        "jcr-mmr-002.session.begin",
    ]
    controller.disconnect(close_client=True)
    assert not controller.connected
    assert [method for method, _ in bridge.state.calls[-2:]] == [
        "jcr-mmr-002.session.end",
        "jcr-mmr-002.lease.release",
    ]


def test_connect_without_lease_uses_lease_id_zero(factory, bridge):
    controller = factory(manage_lease=False)
    assert controller.lease_id is None
    assert bridge.state.hello["source"] == "NONE"
    assert bridge.state.hello["lease_bound"] is False
    begin = next(params for method, params in bridge.state.calls if method == "jcr-mmr-002.session.begin")
    assert begin["lease_id"] == 0
    result = controller.infer_once(task="pick")
    assert "lease_id" not in result.action_chunk


# -- inference ----------------------------------------------------------


def test_infer_once_builds_and_submits_a_chunk(factory, bridge):
    metrics = Metrics()
    controller = factory(metrics=metrics)
    result = controller.infer_once(task="pick the bottle")
    assert result.observation_id == 101
    assert result.sequence_id == 1
    assert result.session_id == 7
    assert result.ack["accepted"] is True
    chunk = result.action_chunk
    assert chunk["schema"] == "ercs.crosslayer.action_chunk.v1"
    assert chunk["based_on_observation_id"] == 101
    assert chunk["sequence_id"] == 1
    assert chunk["session_id"] == 7
    assert chunk["lease_id"] == 100
    assert chunk["client_id"] == 3
    assert chunk["policy"]["policy_id"] == "jcr-mmr-002-test"
    assert chunk["policy"]["action_domain_mask"] == 60
    assert chunk["action_domain"] == "JOINT_POSITION"
    assert len(chunk["knots"]) == 2
    assert chunk["knots"][0]["time_from_start_ms"] == 0
    assert chunk["knots"][1]["time_from_start_ms"] == 50
    assert chunk["knots"][0]["dual_arm_joint_position"] == [0.0] * 14
    submitted = dict(bridge.state.submitted[0])
    submitted.pop("schema_version")
    assert submitted == chunk
    assert len(metrics.samples) == 1
    assert metrics.samples[0].accepted is True
    assert metrics.failures == []
    assert result.timings["media_skew_s"] == pytest.approx(0.05)
    assert result.timings["observation_age_s"] >= 0
    assert result.deadline_ns > result.source_timestamp_ns


def test_dry_run_builds_the_chunk_without_submitting(factory, bridge):
    metrics = Metrics()
    controller = factory(metrics=metrics)
    result = controller.infer_once(task="pick", submit=False)
    assert result.submitted is False
    assert result.ack == {}
    assert result.action_chunk["sequence_id"] == 1
    assert bridge.state.submitted == []
    assert metrics.samples == []


def test_each_step_advances_the_sequence(factory, bridge):
    controller = factory()
    first = controller.infer_once(task="pick")
    second = controller.infer_once(task="pick", after_observation_id=first.observation_id)
    assert (first.sequence_id, second.sequence_id) == (1, 2)
    assert bridge.state.methods().count("jcr-mmr-002.lease.renew") == 2
    assert bridge.state.methods().count("jcr-mmr-002.safety") == 2


def test_explicit_sequence_id_is_honored(factory):
    controller = factory()
    result = controller.infer_once(task="pick", sequence_id=42)
    assert result.sequence_id == 42


def test_cancel_and_status(factory, bridge):
    controller = factory()
    assert controller.status(3)["status"] == "EXECUTING"
    assert controller.cancel(3)["canceled"] is True


# -- fault handling -----------------------------------------------------


def test_safety_stop_latches_until_cleared(factory, bridge):
    metrics = Metrics()
    controller = factory(metrics=metrics)
    bridge.state.safety["motion_blocked"] = True
    with pytest.raises(JcrMmr002SafetyStop):
        controller.infer_once(task="pick")
    assert controller.fault is not None and "safety" in controller.fault
    with pytest.raises(JcrMmr002Faulted):
        controller.infer_once(task="pick")
    assert metrics.failures == []
    bridge.state.safety["motion_blocked"] = False
    controller.clear_fault()
    assert controller.infer_once(task="pick").sequence_id == 1


def test_not_ready_does_not_latch(factory, bridge):
    metrics = Metrics()
    controller = factory(metrics=metrics)
    bridge.state.observation_mode = "not_ready"
    with pytest.raises(JcrMmr002NotReady):
        controller.infer_once(task="pick")
    assert controller.fault is None
    assert metrics.not_ready == 1
    bridge.state.observation_mode = "ok"
    assert controller.infer_once(task="pick").sequence_id == 1


def test_infer_next_polls_until_ready(factory, bridge):
    metrics = Metrics()
    controller = factory(metrics=metrics)
    bridge.state.not_ready_times = 2
    now = [0.0]
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        now[0] += seconds

    result = controller.infer_next(
        task="pick",
        timeout_s=1.0,
        poll_s=0.01,
        sleep=sleep,
        clock=lambda: now[0],
    )
    assert result is not None and result.sequence_id == 1
    assert sleeps == [0.01, 0.01]
    assert metrics.not_ready == 2
    assert controller.fault is None


def test_infer_next_times_out_without_latching(factory, bridge):
    controller = factory()
    bridge.state.observation_mode = "not_ready"
    now = [0.0]

    def sleep(seconds):
        now[0] += seconds

    result = controller.infer_next(
        task="pick",
        timeout_s=0.03,
        poll_s=0.01,
        sleep=sleep,
        clock=lambda: now[0],
    )
    assert result is None
    assert controller.fault is None
    assert now[0] == pytest.approx(0.03)


def test_infer_next_validates_timeouts(factory):
    controller = factory()
    with pytest.raises(ValueError, match="timeout_s must be finite and positive"):
        controller.infer_next(task="pick", timeout_s=0)
    with pytest.raises(ValueError, match="poll_s must be finite and positive"):
        controller.infer_next(task="pick", timeout_s=1, poll_s=0)


def test_missing_media_latches(factory, bridge):
    bridge.state.observation = fake_observation(sensors=("base_0_rgb", "left_wrist_0_rgb"))
    controller = factory()
    with pytest.raises(JcrMmr002ObservationError, match="missing media"):
        controller.infer_once(task="pick")
    assert "missing media" in (controller.fault or "")


def test_media_captured_after_anchor_latches(factory, bridge):
    observation = fake_observation()
    observation["media"][0]["media"]["capture_timestamp_ns"] = observation["anchor_timestamp_ns"] + 1
    bridge.state.observation = observation
    controller = factory()
    with pytest.raises(JcrMmr002ObservationError, match="after the observation anchor"):
        controller.infer_once(task="pick")


def test_unauthorized_action_domain_latches(factory, bridge):
    observation = fake_observation()
    observation["authorized_action_domain_mask"] = 4
    bridge.state.observation = observation
    controller = factory()
    with pytest.raises(JcrMmr002ObservationError, match="does not authorize"):
        controller.infer_once(task="pick")


def test_incomplete_observation_latches(factory, bridge):
    observation = fake_observation()
    observation["robot"]["complete"] = False
    bridge.state.observation = observation
    controller = factory()
    with pytest.raises(JcrMmr002ObservationError, match="not complete"):
        controller.infer_once(task="pick")


def test_action_rejection_latches_and_records(factory, bridge):
    metrics = Metrics()
    controller = factory(metrics=metrics)
    bridge.state.ack_mode = "reject"
    with pytest.raises(JcrMmr002ActionRejected) as caught:
        controller.infer_once(task="pick")
    assert caught.value.ack["status_code"] == "STALE"
    assert controller.fault is not None and "rejected" in controller.fault
    assert metrics.samples[0].accepted is False


def test_ack_correlation_mismatch_latches(factory, bridge):
    controller = factory()
    bridge.state.ack_mode = "mismatch"
    with pytest.raises(JcrMmr002RuntimeError, match="ack does not match"):
        controller.infer_once(task="pick")
    assert "ack correlation" in (controller.fault or "")


def test_submit_error_latches(factory, bridge):
    controller = factory()
    bridge.state.ack_mode = "error"
    with pytest.raises(JcrMmr002BridgeError) as caught:
        controller.infer_once(task="pick")
    assert caught.value.code == "LEASED"
    assert "submit failed" in (controller.fault or "")


def test_lease_renewal_failure_latches(factory, bridge):
    controller = factory()
    bridge.state.lease_id = 101
    with pytest.raises(JcrMmr002LeaseError):
        controller.infer_once(task="pick")
    assert "lease renew failed" in (controller.fault or "")


def test_prediction_timeout_latches(factory):
    controller = factory(predictor=Predictor(delay=0.2), predict_timeout_s=0.01)
    started = time.monotonic()
    with pytest.raises(JcrMmr002InferenceTimeout):
        controller.infer_once(task="pick")
    assert time.monotonic() - started < 0.2
    assert "exceeded" in (controller.fault or "")


def test_predictor_error_and_bad_shape_latch(factory):
    controller = factory(predictor=Predictor(error=RuntimeError("boom")))
    with pytest.raises(JcrMmr002PolicyOutputError, match="prediction failed"):
        controller.infer_once(task="pick")
    assert "prediction failed" in (controller.fault or "")

    bad = factory(predictor=Predictor(actions=np.zeros((2, 15), dtype=np.float32)))
    with pytest.raises(JcrMmr002PolicyOutputError, match="cannot be projected"):
        bad.infer_once(task="pick")
    assert "policy output invalid" in (bad.fault or "")


def test_non_finite_actions_latch(factory):
    actions = np.zeros((2, 16), dtype=np.float32)
    actions[0, 0] = np.nan
    controller = factory(predictor=Predictor(actions=actions))
    with pytest.raises(JcrMmr002PolicyOutputError, match="non-finite"):
        controller.infer_once(task="pick")


def test_non_positive_sequence_is_rejected(factory):
    controller = factory()
    with pytest.raises(ValueError, match="sequence_id must be positive"):
        controller.infer_once(task="pick", sequence_id=0)


def test_runtime_samples_feed_the_inference_metrics(factory, bridge):
    metrics_module = pytest.importorskip("jcheng_learning.inference.jcr_mmr_002_metrics")
    metrics = metrics_module.JcrMmr002InferenceMetrics(max_samples=8)
    controller = factory(metrics=metrics)
    controller.infer_once(task="pick")
    controller.infer_once(task="pick")
    summary = metrics.summary()
    assert summary["count"] == 2
    assert summary["accepted"] == 2
    assert summary["rejected"] == 0
    assert summary["total_s"]["p50"] > 0
    assert summary["failures"] == {}

    bridge.state.ack_mode = "reject"
    with pytest.raises(JcrMmr002ActionRejected):
        controller.infer_once(task="pick")
    summary = metrics.summary()
    assert summary["count"] == 3
    assert summary["accepted"] == 2
    assert summary["rejected"] == 1
    assert summary["rejection_rate"] == pytest.approx(1 / 3)


def test_disconnected_controller_is_rejected(bridge):
    controller = JcrMmr002VlaController(
        JcrMmr002BridgeClient(bridge.path, timeout_s=5),
        Predictor(),
        media_fetcher,
        IDENTITY,
        camera_map=CAMERAS,
        image_size=IMAGE_SIZE,
    )
    with pytest.raises(JcrMmr002RuntimeError, match="not connected"):
        controller.infer_once(task="pick")
