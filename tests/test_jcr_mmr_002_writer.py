import hashlib
import json
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from jcheng_learning.errors import DatasetError
from jcheng_learning.lerobot.jcr_mmr_002_media import MappingMediaFetcher
from jcheng_learning.lerobot.jcr_mmr_002_projection import load_sealed_episode, project_episode
from jcheng_learning.lerobot.jcr_mmr_002_writer import write_sealed_episode
from jcheng_learning.native import NativeDatasetReader
from jcheng_learning.validate import validate_dataset

CREATED = "2026-01-01T00:00:00+00:00"


def arm(values):
    return {"joints": {"position": values}}


def state_event(ts_ns):
    return {
        "type": "robot_state",
        "timestamp_ns": ts_ns,
        "left_arm": arm([0.0, 0.5, -0.5, 0.0, 0.0, 0.0, 0.0]),
        "right_arm": arm([-1.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0]),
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
            "left_arm": arm([0.01, 0.51, -0.49, 0.01, 0.01, 0.01, 0.01]),
            "right_arm": arm([-0.99, 0.51, 0.51, 0.01, 0.01, 0.01, 0.01]),
            "left_gripper": {"opening": 0.4},
            "right_gripper": {"opening": 0.6},
        },
    }


def make_episode(tmp_path, *, episode_id="EP:01", opening=0.1):
    root = tmp_path / "sealed"
    root.mkdir(parents=True)
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "episode_id": episode_id,
                "started_timestamp_ns": 0,
                "task": {"instruction": "pick the bottle"},
                "success": True,
            }
        )
    )
    events = [
        state_event(0),
        command_event(20_000_000),
        state_event(40_000_000),
        state_event(80_000_000),
    ]
    events[0]["left_gripper"]["opening"] = opening
    (root / "events.jsonl").write_text(
        "\n".join(json.dumps(event) for event in events) + "\n"
    )
    sealed = load_sealed_episode(root)
    return sealed, project_episode(sealed)


def make_media_episode(tmp_path, *, uri="media://f1.jpg"):
    data = b"\xff\xd8fake-jpeg\xff\xd9"
    sha = hashlib.sha256(data).hexdigest()
    root = tmp_path / "sealed_media"
    root.mkdir(parents=True)
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "episode_id": "ep-media",
                "started_timestamp_ns": 0,
                "task": {"instruction": "pick"},
                "success": True,
            }
        )
    )
    events = [
        state_event(0),
        command_event(20_000_000),
        state_event(40_000_000),
        state_event(80_000_000),
        {
            "type": "media_reference",
            "sensor_id": "front",
            "capture_timestamp_ns": 0,
            "uri": uri,
            "sha256": sha,
            "content_size_bytes": len(data),
        },
        {
            "type": "media_reference",
            "sensor_id": "front",
            "capture_timestamp_ns": 40_000_000,
            "uri": uri,
            "sha256": sha,
            "content_size_bytes": len(data),
        },
    ]
    (root / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n")
    sealed = load_sealed_episode(root)
    return sealed, project_episode(sealed, cameras=("front",)), data, uri


def _jpeg(color):
    buffer = BytesIO()
    Image.new("RGB", (640, 480), color).save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


def make_image_episode(tmp_path):
    root = tmp_path / "sealed_images"
    root.mkdir(parents=True)
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "episode_id": "ep-images",
                "started_timestamp_ns": 0,
                "task": {"instruction": "pick"},
                "success": True,
            }
        )
    )
    cameras = ("front", "wrist_left", "wrist_right")
    events = [
        state_event(0),
        command_event(20_000_000),
        state_event(40_000_000),
        state_event(80_000_000),
    ]
    blobs = {}
    for camera_index, camera in enumerate(cameras):
        for frame_index, ts_ns in enumerate((0, 40_000_000, 80_000_000)):
            data = _jpeg((40 * frame_index + 10 * camera_index,
                          100 + 20 * camera_index,
                          150 + 30 * frame_index))
            uri = f"media://{camera}/{frame_index}.jpg"
            blobs[uri] = data
            events.append(
                {
                    "type": "media_reference",
                    "sensor_id": camera,
                    "capture_timestamp_ns": ts_ns,
                    "uri": uri,
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "content_size_bytes": len(data),
                }
            )
    (root / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n")
    sealed = load_sealed_episode(root)
    projected = project_episode(sealed, cameras=cameras)
    return sealed, projected, blobs


def test_write_validates_and_records(tmp_path):
    sealed, projected = make_episode(tmp_path)
    result = write_sealed_episode(
        sealed, projected, out=tmp_path / "out", created_at=CREATED
    )
    assert result.root.is_dir()
    assert result.record_path.is_file()
    reader = NativeDatasetReader(result.root)
    assert reader.manifest["robot"]["adapter_id"] == "jcr-mmr-002"
    assert reader.manifest["state"]["names"][:2] == ["left_joint1", "left_joint2"]
    episodes = list(reader.episodes())
    assert len(episodes) == 1
    assert episodes[0].episode_id == "ep_01"
    assert len(episodes[0].frames) == 3
    report = validate_dataset(result.root).to_dict()
    assert report["summary"]["result"] == "pass", [
        (check["id"], check["status"], check["message"])
        for check in report["checks"]
        if check["status"] != "pass"
    ]
    record = json.loads(result.record_path.read_text())
    assert record["state"] == "converted"
    assert record["conversion_id"] == result.conversion_id
    assert record["root_hash"] == result.digest


def test_retry_reuses_converted_target(tmp_path):
    sealed, projected = make_episode(tmp_path)
    first = write_sealed_episode(
        sealed, projected, out=tmp_path / "out", created_at=CREATED
    )
    second = write_sealed_episode(
        sealed, projected, out=tmp_path / "out", created_at=CREATED
    )
    assert second.reused is True
    assert second.root == first.root
    assert second.digest == first.digest
    assert second.conversion_id == first.conversion_id


def test_target_without_record_is_protected(tmp_path):
    sealed, projected = make_episode(tmp_path)
    first = write_sealed_episode(
        sealed, projected, out=tmp_path / "out", created_at=CREATED
    )
    first.record_path.unlink()
    with pytest.raises(DatasetError, match="without a conversion record"):
        write_sealed_episode(sealed, projected, out=tmp_path / "out", created_at=CREATED)


def test_failed_attempt_is_recorded_and_cleaned(tmp_path):
    sealed, projected = make_episode(tmp_path)
    with pytest.raises(DatasetError):
        write_sealed_episode(
            sealed, projected, out=tmp_path / "out", fps=0, created_at=CREATED
        )
    records = list((tmp_path / "out").glob("*.conversion.json"))
    assert len(records) == 1
    record = json.loads(records[0].read_text())
    assert record["state"] == "failed"
    assert "fps" in record["error"]
    assert not list((tmp_path / "out").glob(".*.partial-*"))


def test_changed_event_stream_changes_identity(tmp_path):
    sealed, projected = make_episode(tmp_path, opening=0.1)
    first = write_sealed_episode(
        sealed, projected, out=tmp_path / "out", created_at=CREATED
    )
    sealed2, projected2 = make_episode(tmp_path / "other", opening=0.9)
    second = write_sealed_episode(
        sealed2, projected2, out=tmp_path / "out2", created_at=CREATED
    )
    assert first.conversion_id != second.conversion_id


def test_wrong_profile_is_rejected(tmp_path):
    sealed, projected = make_episode(tmp_path)
    with pytest.raises(DatasetError, match="jcr-mmr-002"):
        write_sealed_episode(
            sealed, projected, out=tmp_path / "out", profile_id="piper_x",
            created_at=CREATED,
        )


def test_media_verification_is_recorded(tmp_path):
    sealed, projected, data, uri = make_media_episode(tmp_path)
    fetcher = MappingMediaFetcher({uri: data})
    result = write_sealed_episode(
        sealed, projected, out=tmp_path / "out", created_at=CREATED,
        media_fetcher=fetcher,
    )
    record = json.loads(result.record_path.read_text())
    assert record["media_verification"]["verified"] == 1
    assert record["media_verification"]["bytes"] == len(data)
    assert fetcher.calls == 1


def test_media_mismatch_fails_the_conversion(tmp_path):
    sealed, projected, data, uri = make_media_episode(tmp_path)
    with pytest.raises(DatasetError, match="sha256 mismatch"):
        write_sealed_episode(
            sealed, projected, out=tmp_path / "out", created_at=CREATED,
            media_fetcher=MappingMediaFetcher({uri: b"x" * len(data)}),
        )
    records = list((tmp_path / "out").glob("*.conversion.json"))
    assert len(records) == 1
    record = json.loads(records[0].read_text())
    assert record["state"] == "failed"
    assert not [p for p in (tmp_path / "out").glob("jcr-mmr-002-*") if p.is_dir()]
    assert not list((tmp_path / "out").glob(".*.partial-*"))


def test_attach_media_writes_images(tmp_path):
    sealed, projected, blobs = make_image_episode(tmp_path)
    result = write_sealed_episode(
        sealed, projected, out=tmp_path / "out", created_at=CREATED,
        media_fetcher=MappingMediaFetcher(blobs), attach_media=True,
    )
    reader = NativeDatasetReader(result.root)
    episode = next(iter(reader.episodes()))
    assert episode.image(0, "front").shape == (480, 640, 3)
    assert episode.image(1, "wrist_left").shape == (480, 640, 3)
    assert episode.image(2, "wrist_right").shape == (480, 640, 3)
    report = validate_dataset(result.root).to_dict()
    assert report["summary"]["result"] == "pass", [
        (check["id"], check["status"], check["message"])
        for check in report["checks"]
        if check["status"] != "pass"
    ]
    record = json.loads(result.record_path.read_text())
    assert record["attach_media"] is True
    assert record["media_verification"]["verified"] == 9


def test_attach_media_requires_fetcher(tmp_path):
    sealed, projected, _blobs = make_image_episode(tmp_path)
    with pytest.raises(DatasetError, match="attach_media requires"):
        write_sealed_episode(
            sealed, projected, out=tmp_path / "out", created_at=CREATED,
            attach_media=True,
        )
