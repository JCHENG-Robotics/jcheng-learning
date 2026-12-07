import copy
import json

import pytest

from jcheng_learning.lerobot.jcr_mmr_002_conversion import (
    conversion_plan,
    projection_digest,
    validate_projection,
)
from jcheng_learning.lerobot.jcr_mmr_002_projection import (
    load_sealed_episode,
    project_episode,
)


def arm(values):
    return {"joints": {"position": values}}


def state_event(ts_ns):
    return {
        "type": "robot_state",
        "timestamp_ns": ts_ns,
        "left_arm": arm(list(range(1, 8))),
        "right_arm": arm(list(range(11, 18))),
        "left_gripper": {"opening": 0.1},
        "right_gripper": {"opening": 0.2},
    }


def command_event(ts_ns):
    return {
        "type": "command",
        "dispatch_timestamp_ns": ts_ns,
        "accepted_domain_mask": 12,
        "command": {
            "sequence_id": 1,
            "left_arm": arm(list(range(21, 28))),
            "right_arm": arm(list(range(31, 38))),
            "left_gripper": {"opening": 0.4},
            "right_gripper": {"opening": 0.6},
        },
    }


def media_event(ts_ns, *, sha="a" * 64, size=100):
    return {
        "type": "media_reference",
        "sensor_id": "front",
        "capture_timestamp_ns": ts_ns,
        "uri": f"media://{ts_ns}.jpg",
        "sha256": sha,
        "content_size_bytes": size,
        "width": 640,
        "height": 480,
    }


def make(tmp_path, events, *, episode_id="ep-1"):
    root = tmp_path / "episode"
    root.mkdir(parents=True)
    (root / "manifest.json").write_text(
        '{"episode_id": "%s", "started_timestamp_ns": 0, "task": {"instruction": "pick"}}'
        % episode_id
    )
    (root / "events.jsonl").write_text(
        "\n".join(json.dumps(event) for event in events) + "\n"
    )
    sealed = load_sealed_episode(root)
    projected = project_episode(sealed, cameras=("front",))
    return sealed, projected


def valid_events():
    return [
        state_event(0),
        command_event(50_000_000),
        state_event(100_000_000),
        media_event(40_000_000),
        media_event(90_000_000),
    ]


def test_valid_plan_is_deterministic(tmp_path):
    sealed, projected = make(tmp_path, valid_events())
    report = validate_projection(projected)
    assert report == {"frames": 2, "media": 1, "cameras": ["front"]}
    plan = conversion_plan(sealed, projected, repo_id="org/jcr-mmr-002")
    assert plan["schema"] == "jcheng.jcr-mmr-002.conversion_plan.v1"
    assert len(plan["conversion_id"]) == 64
    assert plan["features"]["state"]["shape"] == [16]
    assert plan["features"]["action"]["names"][7] == "left_gripper"
    assert plan["frames"] == {
        "count": 2,
        "first_timestamp_ns": 0,
        "last_timestamp_ns": 100_000_000,
        "duration_s": 0.1,
    }
    assert plan["media"]["unique"][0]["frames"] == 2
    assert plan["media"]["total_bytes"] == 100
    assert plan["source"]["events_sha256"] == plan["source"]["events_sha256"]
    assert conversion_plan(sealed, projected, repo_id="org/jcr-mmr-002") == plan


def test_repo_id_changes_conversion_id(tmp_path):
    sealed, projected = make(tmp_path, valid_events())
    first = conversion_plan(sealed, projected, repo_id="org/a")
    second = conversion_plan(sealed, projected, repo_id="org/b")
    assert first["conversion_id"] != second["conversion_id"]


def test_projection_digest_changes_with_frames(tmp_path):
    sealed, projected = make(tmp_path, valid_events())
    before = projection_digest(projected)
    projected.frames[0]["action"][0] = 9.0
    assert projection_digest(projected) != before


def test_wrong_vector_dimension_is_rejected(tmp_path):
    _, projected = make(tmp_path, valid_events())
    projected.frames[0]["state"] = [0.0] * 15
    with pytest.raises(ValueError, match="16-D"):
        validate_projection(projected)


def test_non_finite_vector_is_rejected(tmp_path):
    _, projected = make(tmp_path, valid_events())
    projected.frames[0]["action"][0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        validate_projection(projected)


def test_non_monotonic_timestamp_is_rejected(tmp_path):
    _, projected = make(tmp_path, valid_events())
    projected.frames[1]["timestamp_ns"] = -1
    with pytest.raises(ValueError, match="non-negative"):
        validate_projection(projected)


def test_frame_index_mismatch_is_rejected(tmp_path):
    _, projected = make(tmp_path, valid_events())
    projected.frames[1]["frame_index"] = 5
    with pytest.raises(ValueError, match="frame_index"):
        validate_projection(projected)


def test_unknown_action_source_is_rejected(tmp_path):
    _, projected = make(tmp_path, valid_events())
    projected.frames[0]["action_source"] = "model"
    with pytest.raises(ValueError, match="action_source"):
        validate_projection(projected)


def test_missing_media_sha_can_be_optional(tmp_path):
    events = valid_events()
    events[3] = media_event(40_000_000, sha="")
    events[4] = media_event(90_000_000, sha="")
    _, projected = make(tmp_path, events)
    with pytest.raises(ValueError, match="sha256"):
        validate_projection(projected)
    report = validate_projection(projected, require_media_sha=False)
    assert report["media"] == 2


def test_sidecar_order_mismatch_is_rejected(tmp_path):
    _, projected = make(tmp_path, valid_events())
    projected.sidecar["state_order"] = ["bad"]
    with pytest.raises(ValueError, match="state_order"):
        validate_projection(projected)


def test_conversion_requires_episode_id(tmp_path):
    _sealed, projected = make(tmp_path, valid_events())
    sealed, _ = make(tmp_path / "other", valid_events(), episode_id="")
    with pytest.raises(ValueError, match="episode_id"):
        conversion_plan(sealed, projected, repo_id="org/jcr-mmr-002")
