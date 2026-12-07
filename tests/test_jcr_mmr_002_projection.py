import json

import pytest

from jcheng_learning.lerobot.jcr_mmr_002_projection import (
    load_sealed_episode,
    project_episode,
)


def arm(values):
    return {"joints": {"position": values}}


def state_event(ts_ns, *, left=None, right=None, left_g=0.1, right_g=0.2):
    return {
        "type": "robot_state",
        "timestamp_ns": ts_ns,
        "left_arm": arm(left if left is not None else list(range(1, 8))),
        "right_arm": arm(right if right is not None else list(range(11, 18))),
        "left_gripper": {"opening": left_g},
        "right_gripper": {"opening": right_g},
    }


def command_event(ts_ns, *, mask=12, sequence_id=1, left=None, right=None,
                  left_g=0.4, right_g=0.6):
    return {
        "type": "command",
        "dispatch_timestamp_ns": ts_ns,
        "accepted_domain_mask": mask,
        "command": {
            "sequence_id": sequence_id,
            "source_timestamp_ns": ts_ns - 1_000_000,
            "left_arm": arm(left if left is not None else list(range(21, 28))),
            "right_arm": arm(right if right is not None else list(range(31, 38))),
            "left_gripper": {"opening": left_g},
            "right_gripper": {"opening": right_g},
        },
    }


def media_event(ts_ns, *, sensor="front", frame="f1"):
    return {
        "type": "media_reference",
        "sensor_id": sensor,
        "capture_timestamp_ns": ts_ns,
        "sequence_id": 7,
        "frame_id": frame,
        "uri": f"media://{frame}.jpg",
        "encoding": "jpeg",
        "sha256": "a" * 64,
        "width": 640,
        "height": 480,
    }


def episode(tmp_path, events):
    root = tmp_path / "episode"
    root.mkdir()
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "episode_id": "ep-1",
                "started_timestamp_ns": 0,
                "task": {"instruction": "pick the bottle"},
                "success": True,
            }
        )
    )
    (root / "events.jsonl").write_text(
        "\n".join(json.dumps(event) for event in events) + "\n"
    )
    return root


def test_load_and_project_hold_then_command(tmp_path):
    root = episode(
        tmp_path,
        [
            state_event(0),
            command_event(50_000_000),
            state_event(100_000_000),
        ],
    )
    episode_obj = load_sealed_episode(root)
    projected = project_episode(episode_obj)
    assert len(projected.frames) == 2
    first, second = projected.frames
    assert first["action_source"] == "none"
    assert first["action"] == [0.0] * 16
    assert second["action_source"] == "command"
    assert second["action"] == [
        21.0, 22.0, 23.0, 24.0, 25.0, 26.0, 27.0, 0.4,
        31.0, 32.0, 33.0, 34.0, 35.0, 36.0, 37.0, 0.6,
    ]
    assert second["action_sequence_id"] == 1
    assert second["timestamp"] == pytest.approx(0.1)


def test_rejected_mask_keeps_hold(tmp_path):
    projected = project_episode(
        load_sealed_episode(
            episode(tmp_path, [state_event(0), command_event(50_000_000, mask=0),
                               state_event(100_000_000)])
        )
    )
    assert projected.frames[1]["action_source"] == "hold"
    assert projected.frames[1]["action"] == [0.0] * 16


def test_hand_input_overrides_gripper_lane(tmp_path):
    hand = {
        "type": "teleop_hand_input",
        "timestamp_ns": 60_000_000,
        "left_target_valid": True,
        "left_opening": 0.9,
        "right_target_valid": False,
        "right_opening": 0.1,
    }
    projected = project_episode(
        load_sealed_episode(
            episode(tmp_path, [state_event(0), command_event(50_000_000), hand,
                               state_event(100_000_000)])
        )
    )
    second = projected.frames[1]
    assert second["action"][7] == 0.9
    assert second["action"][15] == 0.6
    assert second["action_source"] == "command"
    assert second["gripper_action_source"] == "teleop_hand_input"


def test_nearest_media_and_sidecar(tmp_path):
    events = [
        state_event(0),
        command_event(50_000_000),
        state_event(100_000_000),
        media_event(40_000_000, frame="f1"),
        media_event(90_000_000, frame="f2"),
        media_event(95_000_000, sensor="wrist_left", frame="w1"),
    ]
    projected = project_episode(
        load_sealed_episode(episode(tmp_path, events)),
        cameras=("front", "wrist_left"),
    )
    front = projected.frames[1]["media"]["front"]
    assert front["frame_id"] == "f2"
    assert front["signed_skew_ns"] == -10_000_000
    assert projected.frames[1]["media"]["wrist_left"]["frame_id"] == "w1"
    assert projected.sidecar["state_order"][0] == "left_joint1"
    assert projected.sidecar["episode"]["episode_id"] == "ep-1"
    assert projected.sidecar["commands"][0]["raw_action"][7] == 0.4


def test_command_after_state_is_not_used(tmp_path):
    projected = project_episode(
        load_sealed_episode(
            episode(tmp_path, [state_event(0), state_event(100_000_000),
                               command_event(150_000_000)])
        )
    )
    assert projected.frames[1]["action_source"] == "hold"
    assert projected.frames[1]["action"] == [0.0] * 16


def test_no_robot_state_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="no robot_state"):
        project_episode(load_sealed_episode(episode(tmp_path, [media_event(0)])))


def test_missing_manifest_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="manifest"):
        load_sealed_episode(tmp_path)
