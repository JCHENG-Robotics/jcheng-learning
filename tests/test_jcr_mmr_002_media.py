import hashlib
import json

import pytest

from jcheng_learning.errors import DatasetError
from jcheng_learning.lerobot.jcr_mmr_002_media import (
    CachingMediaFetcher,
    LocalMediaFetcher,
    MappingMediaFetcher,
    collect_media_refs,
    verify_media,
)
from jcheng_learning.lerobot.jcr_mmr_002_projection import load_sealed_episode, project_episode

DATA = b"\xff\xd8fake-jpeg-bytes\xff\xd9"
SHA = hashlib.sha256(DATA).hexdigest()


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


def media_event(ts_ns, *, uri="media://f1.jpg", sha=SHA, size=len(DATA), sensor="front"):
    return {
        "type": "media_reference",
        "sensor_id": sensor,
        "capture_timestamp_ns": ts_ns,
        "uri": uri,
        "sha256": sha,
        "content_size_bytes": size,
        "width": 640,
        "height": 480,
    }


def make_projection(tmp_path, *, sha=SHA, size=len(DATA), uri="media://f1.jpg"):
    root = tmp_path / "sealed"
    root.mkdir(parents=True)
    (root / "manifest.json").write_text(
        json.dumps({"episode_id": "ep-1", "started_timestamp_ns": 0,
                    "task": {"instruction": "pick"}, "success": True})
    )
    events = [
        state_event(0),
        command_event(20_000_000),
        state_event(40_000_000),
        state_event(80_000_000),
        media_event(0, uri=uri, sha=sha, size=size),
        media_event(40_000_000, uri=uri, sha=sha, size=size),
    ]
    (root / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n")
    sealed = load_sealed_episode(root)
    return sealed, project_episode(sealed, cameras=("front",))


def test_verify_media_fetches_unique_blob_once(tmp_path):
    _, projected = make_projection(tmp_path)
    fetcher = MappingMediaFetcher({"media://f1.jpg": DATA})
    report = verify_media(projected, fetcher)
    assert report["verified"] == 1
    assert report["bytes"] == len(DATA)
    assert report["refs"][0]["frames"] == 3
    assert fetcher.calls == 1


def test_missing_sha_is_rejected(tmp_path):
    _, projected = make_projection(tmp_path, sha="")
    with pytest.raises(DatasetError, match="sha256"):
        verify_media(projected, MappingMediaFetcher({"media://f1.jpg": DATA}))


def test_sha_mismatch_is_rejected(tmp_path):
    _, projected = make_projection(tmp_path)
    with pytest.raises(DatasetError, match="sha256 mismatch"):
        verify_media(
            projected,
            MappingMediaFetcher({"media://f1.jpg": b"x" * len(DATA)}),
        )


def test_size_mismatch_is_rejected(tmp_path):
    _, projected = make_projection(tmp_path, size=len(DATA) + 1)
    with pytest.raises(DatasetError, match="size mismatch"):
        verify_media(projected, MappingMediaFetcher({"media://f1.jpg": DATA}))


def test_missing_media_is_rejected(tmp_path):
    _, projected = make_projection(tmp_path)
    with pytest.raises(DatasetError, match="not available"):
        verify_media(projected, MappingMediaFetcher({}))


def test_local_fetcher_root_and_file_uri(tmp_path):
    (tmp_path / "media").mkdir()
    (tmp_path / "media" / "f1.jpg").write_bytes(DATA)
    assert LocalMediaFetcher(tmp_path / "media").fetch("f1.jpg") == DATA
    assert LocalMediaFetcher().fetch(f"file://{tmp_path / 'media' / 'f1.jpg'}") == DATA
    with pytest.raises(DatasetError, match="relative media path"):
        LocalMediaFetcher().fetch("f1.jpg")
    with pytest.raises(DatasetError, match="unsupported"):
        LocalMediaFetcher().fetch("https://example.com/f1.jpg")


def test_collect_media_refs(tmp_path):
    _, projected = make_projection(tmp_path)
    refs = collect_media_refs(projected)
    assert len(refs) == 1
    assert refs[0]["sensor_id"] == "front"
    assert refs[0]["frames"] == 3


def test_caching_fetcher_fetches_once():
    inner = MappingMediaFetcher({"media://f1.jpg": DATA})
    cached = CachingMediaFetcher(inner)
    assert cached.fetch("media://f1.jpg") == DATA
    assert cached.fetch("media://f1.jpg") == DATA
    assert inner.calls == 1
    assert cached.calls == 1
