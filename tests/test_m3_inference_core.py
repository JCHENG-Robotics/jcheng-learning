from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from jcheng_learning.errors import InferenceRefused
from jcheng_learning.inference import (
    InferenceCore,
    InferenceSettings,
    ModelArtifact,
    Observation,
)
from jcheng_learning.inference.models import (
    ARTIFACT_HASH_INVALID,
    ARTIFACT_MISMATCH,
    ARTIFACT_MISSING,
    CHUNK_MISMATCH,
    FUTURE_OBSERVATION,
    INTENT_SCHEMA,
    INVALID_ACTION,
    INVALID_CLOCK,
    INVALID_STATE,
    POLICY_ERROR,
    PROFILE_INCOMPLETE,
    PROFILE_MISMATCH,
    RATE_EXCEEDED,
    STALE_OBSERVATION,
    STEP_TOO_LARGE,
    UNMEASURED_STATE,
)
from jcheng_learning.io.hashing import file_sha256
from jcheng_learning.profiles import load_profile

STATE = (0.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.05)
TS = 1_000_000_000
NOW = TS + 50_000_000  # 50 ms after the observation


def _artifact(tmp_path: Path) -> ModelArtifact:
    weights = tmp_path / "pretrained_model" / "model.safetensors"
    weights.parent.mkdir()
    weights.write_bytes(b"weights")
    return ModelArtifact.open(weights.parent, "sha256:" + file_sha256(weights))


class FakePolicy:
    def __init__(self, output=None, action_dim: int = 7, chunk_size: int = 50):
        self.action_dim = action_dim
        self.chunk_size = chunk_size
        self.output = output
        self.calls = 0

    def predict_chunk(self, observation):
        self.calls += 1
        if isinstance(self.output, BaseException):
            raise self.output
        if callable(self.output):
            return self.output(observation)
        return self.output


def _chunk(state=STATE, steps: int = 50, joint_delta: float = 0.001):
    rows = []
    for step in range(steps):
        rows.append(
            [
                value + (joint_delta * step if dim < 6 else 0.0)
                for dim, value in enumerate(state)
            ]
        )
    return rows


def _core(
    tmp_path: Path,
    *,
    output=None,
    settings: InferenceSettings | None = None,
    profile=None,
    policy=None,
) -> InferenceCore:
    return InferenceCore(
        profile=profile or load_profile("piper_x"),
        artifact=_artifact(tmp_path),
        policy=policy or FakePolicy(output if output is not None else _chunk()),
        settings=settings,
    )


def _obs(now_ns: int, *, age_ms: float = 10.0, state=STATE, truth="measured"):
    return Observation(
        timestamp_ns=now_ns - int(round(age_ms * 1_000_000)),
        state=state,
        truth=truth,
    )


def test_proposal_is_bounded_and_serializable(tmp_path):
    core = _core(tmp_path)
    proposal = core.propose(Observation(TS, STATE, truth="measured"), now_ns=NOW)
    assert proposal.schema == INTENT_SCHEMA
    assert proposal.steps == 50
    assert proposal.action_dim == 7
    assert proposal.positions == tuple(tuple(row) for row in _chunk())
    assert not any(any(row) for row in proposal.clamped)
    assert proposal.artifact_sha256.startswith("sha256:")
    assert proposal.step_interval_ns == 33_333_333
    assert proposal.duration_s == pytest.approx(50 / 30)
    assert proposal.max_velocity_rad_s == pytest.approx(3.0)
    payload = proposal.as_dict()
    assert json.loads(json.dumps(payload))["schema"] == INTENT_SCHEMA
    assert payload["profile"] == {"id": "piper_x", "version": "1.0.0"}


def test_clamps_and_preserves_raw(tmp_path):
    state = (2.60, 1.0, -1.0, 0.0, 0.0, 0.0, 0.05)
    rows = [[2.65, 1.0, -1.0, 0.0, 0.0, 0.0, 0.05] for _ in range(50)]
    core = _core(tmp_path, output=rows)
    proposal = core.propose(Observation(TS, state, truth="measured"), now_ns=NOW)
    assert proposal.positions[0][0] == pytest.approx(2.6179938)
    assert proposal.raw_positions[0][0] == pytest.approx(2.65)
    assert proposal.clamped[0][0] is True
    assert not any(proposal.clamped[0][1:])


def test_step_too_large_from_measured_state(tmp_path):
    rows = [[0.2, 1.0, -1.0, 0.0, 0.0, 0.0, 0.05] for _ in range(50)]
    core = _core(tmp_path, output=rows)
    with pytest.raises(InferenceRefused) as caught:
        core.propose(Observation(TS, STATE, truth="measured"), now_ns=NOW)
    assert caught.value.reason == STEP_TOO_LARGE


def test_step_too_large_between_chunk_rows(tmp_path):
    rows = []
    for step in range(50):
        rows.append([0.2 * step, 1.0, -1.0, 0.0, 0.0, 0.0, 0.05])
    core = _core(tmp_path, output=rows)
    with pytest.raises(InferenceRefused) as caught:
        core.propose(Observation(TS, STATE, truth="measured"), now_ns=NOW)
    assert caught.value.reason == STEP_TOO_LARGE


def test_gripper_step_uses_its_own_bound(tmp_path):
    rows = [[0.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.05 + 0.02] for _ in range(50)]
    core = _core(tmp_path, output=rows)
    with pytest.raises(InferenceRefused) as caught:
        core.propose(Observation(TS, STATE, truth="measured"), now_ns=NOW)
    assert caught.value.reason == STEP_TOO_LARGE


def test_rate_limit(tmp_path):
    core = _core(tmp_path)
    core.propose(_obs(NOW), now_ns=NOW)
    with pytest.raises(InferenceRefused) as caught:
        core.propose(_obs(NOW + 500_000_000), now_ns=NOW + 500_000_000)
    assert caught.value.reason == RATE_EXCEEDED
    core.propose(_obs(NOW + 1_000_000_000), now_ns=NOW + 1_000_000_000)


def test_stale_observation(tmp_path):
    core = _core(tmp_path)
    with pytest.raises(InferenceRefused) as caught:
        core.propose(_obs(NOW, age_ms=300), now_ns=NOW)
    assert caught.value.reason == STALE_OBSERVATION


def test_future_observation(tmp_path):
    core = _core(tmp_path)
    with pytest.raises(InferenceRefused) as caught:
        core.propose(Observation(TS + 1, STATE, truth="measured"), now_ns=TS)
    assert caught.value.reason == FUTURE_OBSERVATION


def test_invalid_clock(tmp_path):
    core = _core(tmp_path)
    with pytest.raises(InferenceRefused) as caught:
        core.propose(Observation(TS, STATE, truth="measured"), now_ns=0)
    assert caught.value.reason == INVALID_CLOCK


def test_unmeasured_state_is_refused_by_default(tmp_path):
    core = _core(tmp_path)
    with pytest.raises(InferenceRefused) as caught:
        core.propose(_obs(NOW, truth="commanded"), now_ns=NOW)
    assert caught.value.reason == UNMEASURED_STATE


def test_unmeasured_state_can_be_allowed_explicitly(tmp_path):
    core = _core(
        tmp_path, settings=InferenceSettings(require_measured_state=False)
    )
    proposal = core.propose(_obs(NOW, truth="commanded"), now_ns=NOW)
    assert proposal.steps == 50


def test_observation_truth_defaults_to_unknown(tmp_path):
    core = _core(tmp_path)
    with pytest.raises(InferenceRefused) as caught:
        core.propose(Observation(TS, STATE), now_ns=NOW)
    assert caught.value.reason == UNMEASURED_STATE


@pytest.mark.parametrize("state", [(0.0, 1.0), STATE + (0.0,), (0.0,) * 6 + (float("nan"),)])
def test_invalid_state(tmp_path, state):
    core = _core(tmp_path)
    with pytest.raises(InferenceRefused) as caught:
        core.propose(_obs(NOW, state=state), now_ns=NOW)
    assert caught.value.reason == INVALID_STATE


def test_non_numeric_state(tmp_path):
    core = _core(tmp_path)
    with pytest.raises(InferenceRefused) as caught:
        core.propose(_obs(NOW, state=("a",) * 7), now_ns=NOW)
    assert caught.value.reason == INVALID_STATE


@pytest.mark.parametrize(
    "output",
    [
        [[0.0] * 7] * 49,
        [[0.0] * 6] * 50,
        [[0.0] * 6 + [float("nan")]] * 50,
        [0.0] * 7,
        [["x"] * 7] * 50,
    ],
)
def test_invalid_action(tmp_path, output):
    core = _core(tmp_path, output=output)
    with pytest.raises(InferenceRefused) as caught:
        core.propose(_obs(NOW), now_ns=NOW)
    assert caught.value.reason == INVALID_ACTION


def test_policy_error_is_refused(tmp_path):
    core = _core(tmp_path, output=RuntimeError("boom"))
    with pytest.raises(InferenceRefused) as caught:
        core.propose(_obs(NOW), now_ns=NOW)
    assert caught.value.reason == POLICY_ERROR


def test_artifact_missing(tmp_path):
    with pytest.raises(InferenceRefused) as caught:
        ModelArtifact.open(tmp_path / "missing", "0" * 64)
    assert caught.value.reason == ARTIFACT_MISSING


def test_artifact_mismatch(tmp_path):
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"weights")
    with pytest.raises(InferenceRefused) as caught:
        ModelArtifact.open(weights, "0" * 64)
    assert caught.value.reason == ARTIFACT_MISMATCH


def test_artifact_hash_invalid(tmp_path):
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"weights")
    with pytest.raises(InferenceRefused) as caught:
        ModelArtifact.open(weights, "not-a-hash")
    assert caught.value.reason == ARTIFACT_HASH_INVALID


def test_artifact_accepts_a_bare_hex_hash(tmp_path):
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"weights")
    artifact = ModelArtifact.open(weights, file_sha256(weights))
    assert artifact.sha256 == "sha256:" + file_sha256(weights)


def test_policy_dimension_mismatch(tmp_path):
    with pytest.raises(InferenceRefused) as caught:
        _core(tmp_path, policy=FakePolicy(_chunk(), action_dim=6))
    assert caught.value.reason == PROFILE_MISMATCH


def test_policy_chunk_mismatch(tmp_path):
    with pytest.raises(InferenceRefused) as caught:
        _core(tmp_path, policy=FakePolicy(_chunk(), chunk_size=49))
    assert caught.value.reason == CHUNK_MISMATCH


def test_profile_with_a_missing_joint_limit(tmp_path):
    profile = load_profile("piper_x")
    bad = replace(profile.joints[0], lower=None)
    profile = replace(profile, joints=(bad, *profile.joints[1:]))
    with pytest.raises(InferenceRefused) as caught:
        _core(tmp_path, profile=profile)
    assert caught.value.reason == PROFILE_INCOMPLETE


def test_profile_with_an_unknown_gripper_range(tmp_path):
    profile = load_profile("piper_x")
    profile = replace(profile, gripper=replace(profile.gripper, closed=None))
    with pytest.raises(InferenceRefused) as caught:
        _core(tmp_path, profile=profile)
    assert caught.value.reason == PROFILE_INCOMPLETE


def test_refusal_carries_an_exit_code_and_reason(tmp_path):
    core = _core(tmp_path)
    with pytest.raises(InferenceRefused) as caught:
        core.propose(_obs(NOW, age_ms=300), now_ns=NOW)
    assert caught.value.reason == STALE_OBSERVATION
    assert caught.value.exit_code == 5


def test_inference_package_has_no_runtime_imports():
    package = Path(__file__).resolve().parents[1] / "src" / "jcheng_learning" / "inference"
    for path in package.glob("*.py"):
        text = path.read_text(encoding="utf-8")
        for token in ("import rclpy", "import torch", "import lerobot", "import serial"):
            assert token not in text, f"{path.name} imports {token}"
