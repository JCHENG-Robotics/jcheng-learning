import hashlib
import json
from pathlib import Path

from jcheng_learning.cli import main
from jcheng_learning.qc import PLAN_SCHEMA, REVIEWS_SCHEMA, _decide, _encode
from jcheng_learning.qc_bridge import (
    BRIDGE_SCHEMA,
    EPISODE_MAP_SCHEMA,
    SNAPSHOT_SCHEMA,
    reviewer_alias,
    snapshot_sha256,
)


def _sha256_file(path):
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _episode(number, status="passed", *, verdict=None, reviewer=None, task=None,
             version=None, fingerprint=None, source_episode=None):
    reviewed = status in {"passed", "failed", "reconsideration_pending"}
    if verdict is None:
        verdict = {"passed": "pass", "reconsideration_pending": "pass", "failed": "fail"}.get(status)
    if reviewer is None and reviewed:
        reviewer = "审核甲" if number == 0 else "审核乙"
    if task is None and reviewed:
        task = 10 + number
    if version is None and reviewed:
        version = 1
    if fingerprint is None:
        fingerprint = f"{number:02d}" + "a" * 62
    return {
        "episode": number,
        "source_batch": "src-1",
        "source_episode": 10 + number if source_episode is None else source_episode,
        "fingerprint": fingerprint,
        "frames": 4 + number,
        "views": ["observation.images.top"],
        "review_task": task,
        "review_version": version,
        "verdict": verdict,
        "status": status,
        "reviewed_by": reviewer,
        "reviewed_at": "2026-12-19T00:00:00+00:00" if reviewed else None,
        "exclusion_reason": None if status == "passed" else status,
        "exclusion_reasons": [] if status == "passed" else [status],
        "evidence": {"status": "current", "qualified": True, "result": "pass",
                     "source_sha256": "a" * 64, "report_sha256": "b" * 64},
    }


def _snapshot(episodes, *, qualified=True, consistent=True, qc_qualified=False):
    candidates = [
        {"episode": row["episode"], "fingerprint": row["fingerprint"],
         "review_task": row["review_task"], "review_version": row["review_version"]}
        for row in episodes if row["status"] == "passed"
    ]
    evidence = {"status": "current" if (qualified or qc_qualified) else "stale",
                "qualified": qualified, "result": "pass",
                "source_sha256": "a" * 64, "report_sha256": "b" * 64}
    if qc_qualified:
        evidence["qc_qualified"] = True
    document = {
        "schema": SNAPSHOT_SCHEMA,
        "dataset": "share38:source:task",
        "scenario": "lab",
        "task": "tray",
        "source": "/source",
        "source_batches": sorted({row["source_batch"] for row in episodes}),
        "catalog_revision": "rev-1",
        "batch_id": "batch-1",
        "generated_at": "2026-12-19T00:00:00+00:00",
        "generated_by": "主管",
        "evidence": evidence,
        "counts": {"total": len(episodes), "candidates": len(candidates),
                   "excluded": len(episodes) - len(candidates), "exclusions": {}},
        "episodes": episodes,
        "candidates": candidates,
        "reconciliation": {"entries": len(candidates), "snapshot_candidates": len(candidates),
                           "consistent": consistent},
    }
    document["snapshot_sha256"] = snapshot_sha256(document)
    return document


def _plan(episode_ids=("ep_0000", "ep_0001")):
    return {
        "schema": PLAN_SCHEMA,
        "dataset": {"id": "native-test-00000000", "root_sha256": "sha256:" + "c" * 64},
        "policy": {"sample_size": len(episode_ids), "max_failure_percent": 50},
        "sample": [
            {"episode_id": episode_id,
             "episode_digest": hashlib.sha256(("digest:" + episode_id).encode()).hexdigest()}
            for episode_id in episode_ids
        ],
    }


def _mapping(snapshot, plan, *, entries=None):
    if entries is None:
        entries = []
        for index, sample in enumerate(plan["sample"]):
            episode = snapshot["episodes"][index]
            entries.append({
                "episode_id": sample["episode_id"],
                "episode_digest": sample["episode_digest"],
                "studio_episode": episode["episode"],
                "source_batch": episode["source_batch"],
                "source_episode": episode["source_episode"],
                "fingerprint": episode["fingerprint"],
                "review_task": episode["review_task"],
                "review_version": episode["review_version"],
            })
    return {
        "schema": EPISODE_MAP_SCHEMA,
        "dataset": snapshot["dataset"],
        "snapshot_sha256": snapshot["snapshot_sha256"],
        "episodes": entries,
    }


def _write(path, payload):
    path.write_bytes(_encode(payload))
    return path


def _run(tmp_path, snapshot, plan, mapping, name="case"):
    folder = tmp_path / name
    folder.mkdir(parents=True, exist_ok=True)
    snapshot_path = _write(folder / "snapshot.json", snapshot)
    plan_path = _write(folder / "plan.json", plan)
    mapping_path = _write(folder / "mapping.json", mapping)
    reviews_path = folder / "reviews.json"
    report_path = folder / "bridge.json"
    code = main([
        "qc", "bridge", "--snapshot", str(snapshot_path), "--plan", str(plan_path),
        "--mapping", str(mapping_path), "--out", str(reviews_path),
        "--report", str(report_path),
    ])
    return code, snapshot_path, plan_path, mapping_path, reviews_path, report_path


def test_bridge_converts_explicit_reviews_and_preserves_sources(tmp_path):
    snapshot = _snapshot([_episode(0, "passed"), _episode(1, "failed")])
    plan = _plan()
    mapping = _mapping(snapshot, plan)
    code, snapshot_path, plan_path, mapping_path, reviews_path, report_path = _run(
        tmp_path, snapshot, plan, mapping)

    assert code == 0
    reviews = json.loads(reviews_path.read_text(encoding="utf-8"))
    assert reviews["schema"] == REVIEWS_SCHEMA
    assert reviews["plan_sha256"] == _sha256_file(plan_path)
    assert reviews["reviews"] == [
        {"episode_id": "ep_0000", "verdict": "pass", "reviewer": reviewer_alias("审核甲")},
        {"episode_id": "ep_0001", "verdict": "fail", "reviewer": reviewer_alias("审核乙")},
    ]
    assert "审核甲" not in reviews_path.read_text(encoding="utf-8")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["schema"] == BRIDGE_SCHEMA
    assert report["status"] == "ready" and report["blockers"] == []
    assert report["snapshot"]["snapshot_sha256"] == snapshot["snapshot_sha256"]
    assert report["plan"]["plan_sha256"] == reviews["plan_sha256"]
    assert report["mapping_sha256"] == _sha256_file(mapping_path)
    assert report["reviews_sha256"] == _sha256_file(reviews_path)
    first = report["samples"][0]
    assert (first["review_task"], first["review_version"]) == (10, 1)
    assert first["source_reviewer"] == "审核甲"
    assert first["reviewer_alias"] == reviewer_alias("审核甲")
    assert first["converted"] is True and first["status"] == "passed"
    assert report["counts"] == {"samples": 2, "reviews": 2, "pass": 1, "fail": 1, "pending": 0}
    decision = _decide(plan, reviews)
    assert decision["status"] == "approved" and decision["episode_ids"] == ["ep_0000"]

    second = _run(tmp_path / "repeat", snapshot, plan, mapping)
    assert second[4].read_bytes() == reviews_path.read_bytes()
    assert second[5].read_bytes() == report_path.read_bytes()


def test_bridge_leaves_missing_and_pending_reviews_empty(tmp_path):
    snapshot = _snapshot([
        _episode(0, "reconsideration_pending"),
        _episode(1, "unreviewed"),
    ])
    plan = _plan()
    code, _, _, _, reviews_path, report_path = _run(
        tmp_path, snapshot, plan, _mapping(snapshot, plan))

    assert code == 0
    reviews = json.loads(reviews_path.read_text(encoding="utf-8"))
    assert reviews["reviews"] == []
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["status"] == "ready"
    assert report["counts"] == {"samples": 2, "reviews": 0, "pass": 0, "fail": 0, "pending": 2}
    assert [row["reason"] for row in report["samples"]] == [
        "reconsideration_pending", "review_pending"]
    assert all(row["converted"] is False for row in report["samples"])
    assert [row["source_reviewer"] for row in report["samples"]] == ["审核甲", None]
    assert _decide(plan, reviews)["status"] == "pending_reviews"
    assert _decide(plan, reviews)["counts"]["missing"] == 2


def test_bridge_accepts_qc_admitted_snapshot(tmp_path):
    snapshot = _snapshot(
        [_episode(0, "passed"), _episode(1, "failed")],
        qualified=False, qc_qualified=True,
    )
    plan = _plan()
    code, _, _, _, reviews_path, report_path = _run(
        tmp_path, snapshot, plan, _mapping(snapshot, plan))
    assert code == 0
    assert json.loads(report_path.read_text(encoding="utf-8"))["status"] == "ready"
    assert len(json.loads(reviews_path.read_text(encoding="utf-8"))["reviews"]) == 2


def test_bridge_keeps_existing_pass_while_other_sample_is_pending(tmp_path):
    snapshot = _snapshot([_episode(0, "passed"), _episode(1, "unreviewed")])
    plan = _plan()
    code, _, _, _, reviews_path, report_path = _run(
        tmp_path, snapshot, plan, _mapping(snapshot, plan))

    assert code == 0
    reviews = json.loads(reviews_path.read_text(encoding="utf-8"))
    assert [row["episode_id"] for row in reviews["reviews"]] == ["ep_0000"]
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["counts"] == {"samples": 2, "reviews": 1, "pass": 1, "fail": 0, "pending": 1}
    assert _decide(plan, reviews)["status"] == "pending_reviews"


def _assert_blocked(report_path, reviews_path, code, expected):
    assert code == 1
    assert not reviews_path.exists()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["schema"] == BRIDGE_SCHEMA and report["status"] == "blocked"
    assert expected in {item["code"] for item in report["blockers"]}
    return report


def test_bridge_blocks_missing_and_duplicate_mapping(tmp_path):
    snapshot = _snapshot([_episode(0, "passed"), _episode(1, "failed")])
    plan = _plan()
    mapping = _mapping(snapshot, plan)
    mapping["episodes"] = mapping["episodes"][:1]
    code, _, _, _, reviews_path, report_path = _run(tmp_path, snapshot, plan, mapping, "missing")
    _assert_blocked(report_path, reviews_path, code, "mapping_missing")

    duplicate_target = _mapping(snapshot, plan)
    duplicate_target["episodes"][1].update({
        "studio_episode": 0, "source_batch": "src-1", "source_episode": 10,
        "fingerprint": snapshot["episodes"][0]["fingerprint"],
    })
    code, _, _, _, reviews_path, report_path = _run(
        tmp_path, snapshot, plan, duplicate_target, "duplicate_target")
    _assert_blocked(report_path, reviews_path, code, "mapping_duplicate_target")

    duplicate_id = _mapping(snapshot, plan)
    duplicate_id["episodes"].append(dict(duplicate_id["episodes"][0], studio_episode=99))
    code, _, _, _, reviews_path, report_path = _run(
        tmp_path, snapshot, plan, duplicate_id, "duplicate_id")
    _assert_blocked(report_path, reviews_path, code, "mapping_duplicate_episode_id")


def test_bridge_blocks_stale_version_source_change_and_identity_mismatch(tmp_path):
    snapshot = _snapshot([_episode(0, "passed"), _episode(1, "failed")])
    plan = _plan()

    stale = _mapping(snapshot, plan)
    stale["episodes"][0]["review_version"] = 2
    code, _, _, _, reviews_path, report_path = _run(tmp_path, snapshot, plan, stale, "stale")
    _assert_blocked(report_path, reviews_path, code, "stale_review_version")

    changed_snapshot = _snapshot([
        _episode(0, "source_changed", fingerprint="f" * 64),
        _episode(1, "failed"),
    ])
    code, _, _, _, reviews_path, report_path = _run(
        tmp_path, changed_snapshot, plan, _mapping(changed_snapshot, plan), "changed")
    _assert_blocked(report_path, reviews_path, code, "source_changed")

    wrong = _mapping(snapshot, plan)
    wrong["episodes"][0]["fingerprint"] = "9" * 64
    code, _, _, _, reviews_path, report_path = _run(tmp_path, snapshot, plan, wrong, "identity")
    _assert_blocked(report_path, reviews_path, code, "mapping_identity_mismatch")


def test_bridge_blocks_digest_tampering_and_unqualified_batch(tmp_path):
    snapshot = _snapshot([_episode(0, "passed"), _episode(1, "failed")])
    plan = _plan()

    tampered = json.loads(json.dumps(snapshot))
    tampered["episodes"][0]["fingerprint"] = "9" * 64
    code, _, _, _, reviews_path, report_path = _run(
        tmp_path, tampered, plan, _mapping(snapshot, plan), "tampered_snapshot")
    _assert_blocked(report_path, reviews_path, code, "snapshot_digest_mismatch")

    wrong_digest = _mapping(snapshot, plan)
    wrong_digest["episodes"][0]["episode_digest"] = "0" * 64
    code, _, _, _, reviews_path, report_path = _run(
        tmp_path, snapshot, plan, wrong_digest, "digest")
    _assert_blocked(report_path, reviews_path, code, "episode_digest_mismatch")

    unqualified = _snapshot([_episode(0, "passed"), _episode(1, "failed")], qualified=False)
    code, _, _, _, reviews_path, report_path = _run(
        tmp_path, unqualified, plan, _mapping(unqualified, plan), "unqualified")
    _assert_blocked(report_path, reviews_path, code, "batch_not_qualified")

    inconsistent = _snapshot([_episode(0, "passed"), _episode(1, "failed")], consistent=False)
    code, _, _, _, reviews_path, report_path = _run(
        tmp_path, inconsistent, plan, _mapping(inconsistent, plan), "inconsistent")
    _assert_blocked(report_path, reviews_path, code, "snapshot_reconciliation_failed")


def test_bridge_blocks_verdict_conflict_and_preserves_existing_output(tmp_path):
    snapshot = _snapshot([
        _episode(0, "passed", verdict="fail"),
        _episode(1, "failed"),
    ])
    plan = _plan()
    code, _, _, _, reviews_path, report_path = _run(
        tmp_path, snapshot, plan, _mapping(snapshot, plan), "conflict")
    _assert_blocked(report_path, reviews_path, code, "verdict_status_mismatch")

    good_snapshot = _snapshot([_episode(0, "passed"), _episode(1, "failed")])
    folder = tmp_path / "existing"
    folder.mkdir()
    existing = folder / "reviews.json"
    existing.write_text("existing contents", encoding="utf-8")
    snapshot_path = _write(folder / "snapshot.json", good_snapshot)
    plan_path = _write(folder / "plan.json", plan)
    mapping_path = _write(folder / "mapping.json", _mapping(good_snapshot, plan))
    code = main([
        "qc", "bridge", "--snapshot", str(snapshot_path), "--plan", str(plan_path),
        "--mapping", str(mapping_path), "--out", str(existing),
        "--report", str(folder / "bridge.json"),
    ])
    assert code == 1
    assert existing.read_text(encoding="utf-8") == "existing contents"
