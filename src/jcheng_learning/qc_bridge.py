"""Convert a Studio batch review snapshot into Learning QC review receipts.

The bridge never invents a verdict. It only converts explicit current pass/fail
conclusions for the episodes in a frozen QC plan, binds the exact plan digest,
and records every sample's source task, version, reviewer alias and snapshot
origin. Missing or stale states are reported instead of being filled in.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

from .errors import DatasetError
from .qc import PLAN_SCHEMA, REVIEWS_SCHEMA, _encode, _read_artifact, _sha256

BRIDGE_SCHEMA = "jcheng.dataset-qc-bridge.v1"
EPISODE_MAP_SCHEMA = "jcheng.studio-episode-map.v1"
SNAPSHOT_SCHEMA = "studio.review-snapshot.v1"

_DIGEST = re.compile(r"^[0-9a-f]{64}$")
_MAPPING_REQUIRED = {
    "episode_id", "episode_digest", "studio_episode",
    "source_batch", "source_episode", "fingerprint",
}
_MAPPING_KEYS = _MAPPING_REQUIRED | {"review_task", "review_version"}
_SNAPSHOT_EPISODE_KEYS = {
    "episode", "source_batch", "source_episode", "fingerprint",
    "review_task", "review_version", "verdict", "status",
    "reviewed_by", "reviewed_at",
}
_PENDING_REASONS = {
    "unreviewed": "review_pending",
    "queued": "review_pending",
    "assigned": "review_pending",
    "review_pending": "review_pending",
    "reconsideration_pending": "reconsideration_pending",
    "pending": "verdict_pending",
}


def snapshot_sha256(document: dict[str, Any]) -> str:
    """Digest the stable content of a Studio snapshot (time and author excluded)."""
    content = {
        key: value for key, value in document.items()
        if key not in {"generated_at", "generated_by", "snapshot_sha256"}
    }
    return hashlib.sha256(
        json.dumps(content, sort_keys=True, ensure_ascii=False,
                   separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def reviewer_alias(name: str) -> str:
    """Return a stable pseudonym so Studio reviewer names do not enter QC output."""
    return "studio-" + hashlib.sha256(
        ("jcheng-studio-reviewer:" + name.strip()).encode("utf-8")
    ).hexdigest()[:16]


def _blocker(code: str, message: str, **detail: Any) -> dict[str, Any]:
    return {"code": code, "message": message, **detail}


def _write_json(path: Path, payload: dict[str, Any], protected: set[Path]) -> bytes:
    target = Path(path).resolve()
    if target in protected:
        raise DatasetError(f"QC output must not overwrite an input: {path}")
    data = _encode(payload)
    try:
        if target.exists():
            raise FileExistsError
        parent = target.parent
        parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".dataset-qc-bridge-", dir=parent) as staging:
            temp = Path(staging) / "artifact.json"
            temp.write_bytes(data)
            os.link(temp, target)
    except FileExistsError as exc:
        raise DatasetError(f"QC output already exists: {path}") from exc
    except (OSError, RuntimeError) as exc:
        raise DatasetError(f"cannot write QC artifact {path}: {exc}") from exc
    return data


def _load(path: Path, label: str, blockers: list[dict[str, Any]]) -> tuple[dict[str, Any] | None, bytes]:
    try:
        payload, raw = _read_artifact(Path(path))
    except DatasetError as exc:
        blockers.append(_blocker(f"invalid_{label}", str(exc)))
        return None, b""
    return payload, raw


def _valid_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip()) and value == value.strip() and value.isprintable()


def _reviewer_name(value: Any) -> bool:
    return isinstance(value, str) and 0 < len(value) <= 128 and value == value.strip() and value.isprintable()


def _check_snapshot(snapshot: dict[str, Any] | None, blockers: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    episodes: dict[int, dict[str, Any]] = {}
    if snapshot is None:
        return episodes
    if snapshot.get("schema") != SNAPSHOT_SCHEMA:
        blockers.append(_blocker("snapshot_schema_invalid", "expected studio.review-snapshot.v1"))
    declared = snapshot.get("snapshot_sha256")
    if not isinstance(declared, str) or not _DIGEST.fullmatch(declared):
        blockers.append(_blocker("snapshot_digest_missing", "snapshot_sha256 must be 64 hex"))
    else:
        try:
            actual = snapshot_sha256(snapshot)
        except (TypeError, ValueError) as exc:
            actual = None
            blockers.append(_blocker("snapshot_digest_invalid", f"cannot digest snapshot: {exc}"))
        if actual is not None and actual != declared:
            blockers.append(_blocker("snapshot_digest_mismatch", "snapshot content does not match snapshot_sha256"))
    if not _valid_text(snapshot.get("dataset")):
        blockers.append(_blocker("snapshot_dataset_invalid", "snapshot dataset must be a nonempty string"))
    evidence = snapshot.get("evidence")
    if not isinstance(evidence, dict) or evidence.get("status") != "current" or not (
        evidence.get("qualified") is True or evidence.get("qc_qualified") is True
    ):
        blockers.append(_blocker(
            "batch_not_qualified",
            "snapshot Learning evidence is not current and qualified or QC-admitted",
        ))
    rows = snapshot.get("episodes")
    if not isinstance(rows, list) or not rows:
        blockers.append(_blocker("snapshot_episodes_invalid", "snapshot episodes must be a nonempty list"))
        return episodes
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            blockers.append(_blocker("snapshot_episode_invalid", f"episode row {index} must be an object"))
            continue
        missing = sorted(_SNAPSHOT_EPISODE_KEYS - set(row))
        if missing:
            blockers.append(_blocker(
                "snapshot_episode_fields_missing",
                f"episode row {index} is missing {', '.join(missing)}",
            ))
            continue
        identity = row.get("episode")
        if type(identity) is not int or identity < 0:
            blockers.append(_blocker("snapshot_episode_id_invalid", f"episode row {index} has an invalid episode id"))
            continue
        if identity in episodes:
            blockers.append(_blocker("snapshot_duplicate_episode", f"duplicate Studio episode {identity}"))
            continue
        episodes[identity] = row
    counts = snapshot.get("counts")
    reconciliation = snapshot.get("reconciliation")
    if not isinstance(counts, dict) or counts.get("total") != len(rows):
        blockers.append(_blocker("snapshot_counts_invalid", "snapshot counts.total does not match episodes"))
    if not isinstance(reconciliation, dict) or reconciliation.get("consistent") is not True:
        blockers.append(_blocker(
            "snapshot_reconciliation_failed",
            "snapshot candidates do not reconcile with full-batch entries",
        ))
    return episodes


def _check_plan(plan: dict[str, Any] | None, raw: bytes, blockers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if plan is None:
        return []
    if plan.get("schema") != PLAN_SCHEMA:
        blockers.append(_blocker("plan_schema_invalid", "expected a dataset QC plan"))
    try:
        canonical = _encode(plan)
    except (TypeError, ValueError) as exc:
        blockers.append(_blocker("plan_invalid", f"cannot encode plan: {exc}"))
        return []
    if raw != canonical:
        blockers.append(_blocker("plan_bytes_not_canonical", "plan bytes must match the original canonical plan artifact"))
    if set(plan) != {"schema", "dataset", "policy", "sample"}:
        blockers.append(_blocker("plan_fields_invalid", "plan must contain only schema, dataset, policy and sample"))
    dataset = plan.get("dataset")
    if (not isinstance(dataset, dict) or set(dataset) != {"id", "root_sha256"}
            or not _valid_text(dataset.get("id"))
            or not isinstance(dataset.get("root_sha256"), str)
            or not re.fullmatch(r"sha256:[0-9a-f]{64}", dataset["root_sha256"])):
        blockers.append(_blocker("plan_dataset_invalid", "plan dataset id/root_sha256 is invalid"))
    policy = plan.get("policy")
    sample = plan.get("sample")
    if (not isinstance(policy, dict) or set(policy) != {"sample_size", "max_failure_percent"}
            or type(policy.get("sample_size")) is not int
            or type(policy.get("max_failure_percent")) is not int):
        blockers.append(_blocker("plan_policy_invalid", "plan policy is invalid"))
    if not isinstance(sample, list) or not sample:
        blockers.append(_blocker("plan_sample_invalid", "plan sample must be a nonempty list"))
        return []
    if isinstance(policy, dict) and policy.get("sample_size") != len(sample):
        blockers.append(_blocker("plan_sample_size_mismatch", "plan policy.sample_size does not match sample length"))
    rows = []
    seen: set[str] = set()
    for index, row in enumerate(sample):
        if not isinstance(row, dict) or set(row) != {"episode_id", "episode_digest"}:
            blockers.append(_blocker("plan_sample_item_invalid", f"plan sample {index} must contain episode_id and episode_digest"))
            continue
        episode_id = row.get("episode_id")
        digest = row.get("episode_digest")
        if not _valid_text(episode_id):
            blockers.append(_blocker("plan_sample_episode_invalid", f"plan sample {index} has an invalid episode_id"))
            continue
        if not isinstance(digest, str) or not _DIGEST.fullmatch(digest):
            blockers.append(_blocker("plan_sample_digest_invalid", f"plan sample {episode_id} has an invalid episode_digest", episode_id=episode_id))
            continue
        if episode_id in seen:
            blockers.append(_blocker("plan_duplicate_sample", f"duplicate sample episode {episode_id}", episode_id=episode_id))
            continue
        seen.add(episode_id)
        rows.append({"episode_id": episode_id, "episode_digest": digest})
    return rows


def _parse_mapping(mapping: dict[str, Any] | None, snapshot: dict[str, Any] | None,
                   blockers: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    entries: dict[str, dict[str, Any]] = {}
    if mapping is None:
        return entries
    if mapping.get("schema") != EPISODE_MAP_SCHEMA:
        blockers.append(_blocker("mapping_schema_invalid", "expected jcheng.studio-episode-map.v1"))
    if snapshot is not None:
        if mapping.get("dataset") != snapshot.get("dataset"):
            blockers.append(_blocker("mapping_dataset_mismatch", "mapping dataset does not match snapshot dataset"))
        if "snapshot_sha256" in mapping and mapping["snapshot_sha256"] != snapshot.get("snapshot_sha256"):
            blockers.append(_blocker("mapping_snapshot_mismatch", "mapping snapshot_sha256 does not match snapshot"))
    rows = mapping.get("episodes")
    if not isinstance(rows, list) or not rows:
        blockers.append(_blocker("mapping_episodes_invalid", "mapping episodes must be a nonempty list"))
        return entries
    seen_studio: dict[int, str] = {}
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            blockers.append(_blocker("mapping_entry_invalid", f"mapping entry {index} must be an object"))
            continue
        if not _MAPPING_REQUIRED <= set(row) or not set(row) <= _MAPPING_KEYS:
            blockers.append(_blocker("mapping_entry_fields_invalid", f"mapping entry {index} has invalid fields"))
            continue
        episode_id = row.get("episode_id")
        digest = row.get("episode_digest")
        studio_episode = row.get("studio_episode")
        if (not _valid_text(episode_id) or not isinstance(digest, str) or not _DIGEST.fullmatch(digest)
                or type(studio_episode) is not int or studio_episode < 0
                or not _valid_text(row.get("source_batch"))
                or type(row.get("source_episode")) not in (int, str)
                or not isinstance(row.get("fingerprint"), str) or not _DIGEST.fullmatch(row["fingerprint"])):
            blockers.append(_blocker("mapping_entry_invalid", f"mapping entry {index} has invalid identity fields"))
            continue
        if episode_id in entries:
            blockers.append(_blocker("mapping_duplicate_episode_id", f"duplicate mapping for {episode_id}", episode_id=episode_id))
            continue
        if studio_episode in seen_studio:
            blockers.append(_blocker(
                "mapping_duplicate_target",
                f"Studio episode {studio_episode} is mapped to both {seen_studio[studio_episode]} and {episode_id}",
                episode_id=episode_id,
            ))
            continue
        for key in ("review_task", "review_version"):
            if key in row and row[key] is not None and type(row[key]) is not int:
                blockers.append(_blocker("mapping_entry_invalid", f"mapping entry {episode_id} has invalid {key}", episode_id=episode_id))
        entries[episode_id] = row
        seen_studio[studio_episode] = episode_id
    return entries


def _check_identity(entry: dict[str, Any], snapshot_episode: dict[str, Any] | None,
                    blockers: list[dict[str, Any]]) -> bool:
    if snapshot_episode is None:
        blockers.append(_blocker(
            "mapping_unknown_studio_episode",
            f"mapping for {entry['episode_id']} refers to unknown Studio episode {entry['studio_episode']}",
            episode_id=entry["episode_id"],
        ))
        return False
    mismatched = [
        key for key in ("source_batch", "source_episode", "fingerprint")
        if entry.get(key) != snapshot_episode.get(key)
    ]
    if mismatched:
        blockers.append(_blocker(
            "mapping_identity_mismatch",
            f"mapping for {entry['episode_id']} differs from snapshot on {', '.join(mismatched)}",
            episode_id=entry["episode_id"],
        ))
        return False
    return True


def bridge_studio_reviews(
    snapshot_path: Path,
    plan_path: Path,
    mapping_path: Path,
    out_path: Path,
    report_path: Path,
) -> dict[str, Any]:
    """Write review receipts (when ready) and a bridge provenance/blocker report."""
    inputs = {
        Path(snapshot_path).resolve(),
        Path(plan_path).resolve(),
        Path(mapping_path).resolve(),
    }
    outputs = {Path(out_path).resolve(), Path(report_path).resolve()}
    if len(outputs) != 2:
        raise DatasetError("QC reviews and bridge report need distinct output paths")
    for output in outputs:
        if output in inputs:
            raise DatasetError(f"QC output must not overwrite an input: {output}")
        if output.exists():
            raise DatasetError(f"QC output already exists: {output}")
    blockers: list[dict[str, Any]] = []
    snapshot, _ = _load(Path(snapshot_path), "snapshot", blockers)
    plan, plan_raw = _load(Path(plan_path), "plan", blockers)
    mapping, mapping_raw = _load(Path(mapping_path), "mapping", blockers)

    snapshot_episodes = _check_snapshot(snapshot, blockers)
    plan_samples = _check_plan(plan, plan_raw, blockers)
    mapping_entries = _parse_mapping(mapping, snapshot, blockers)

    identity_ok = {}
    for episode_id, entry in mapping_entries.items():
        snapshot_episode = snapshot_episodes.get(entry["studio_episode"])
        identity_ok[episode_id] = _check_identity(entry, snapshot_episode, blockers)

    reviews: list[dict[str, Any]] = []
    sample_reports: list[dict[str, Any]] = []
    for sample in plan_samples:
        episode_id = sample["episode_id"]
        entry = mapping_entries.get(episode_id)
        report_row: dict[str, Any] = {
            "episode_id": episode_id,
            "episode_digest": sample["episode_digest"],
            "studio_episode": entry.get("studio_episode") if entry else None,
            "source_batch": entry.get("source_batch") if entry else None,
            "source_episode": entry.get("source_episode") if entry else None,
            "fingerprint": entry.get("fingerprint") if entry else None,
            "review_task": None, "review_version": None,
            "status": None, "verdict": None, "converted": False, "reason": None,
            "reviewer_alias": None, "source_reviewer": None, "reviewed_at": None,
        }
        sample_reports.append(report_row)
        if entry is None:
            blockers.append(_blocker("mapping_missing", f"no mapping entry for sampled episode {episode_id}", episode_id=episode_id))
            report_row["reason"] = "mapping_missing"
            continue
        if entry["episode_digest"] != sample["episode_digest"]:
            blockers.append(_blocker("episode_digest_mismatch", f"mapping digest differs from plan sample {episode_id}", episode_id=episode_id))
            report_row["reason"] = "episode_digest_mismatch"
        snapshot_episode = snapshot_episodes.get(entry["studio_episode"])
        if not identity_ok.get(episode_id):
            report_row["reason"] = "mapping_identity_mismatch"
            continue
        assert snapshot_episode is not None
        report_row.update({
            "review_task": snapshot_episode["review_task"],
            "review_version": snapshot_episode["review_version"],
            "status": snapshot_episode["status"],
            "verdict": snapshot_episode["verdict"],
            "source_reviewer": snapshot_episode["reviewed_by"],
            "reviewed_at": snapshot_episode["reviewed_at"],
        })
        if snapshot_episode["status"] == "source_changed":
            blockers.append(_blocker("source_changed", f"snapshot marks {episode_id} as source_changed", episode_id=episode_id))
            report_row["reason"] = "source_changed"
            continue
        if "review_task" in entry and entry["review_task"] is not None and entry["review_task"] != snapshot_episode["review_task"]:
            blockers.append(_blocker("stale_review_version", f"mapping review_task for {episode_id} is no longer current", episode_id=episode_id))
            report_row["reason"] = "stale_review_version"
            continue
        if "review_version" in entry and entry["review_version"] is not None and entry["review_version"] != snapshot_episode["review_version"]:
            blockers.append(_blocker("stale_review_version", f"mapping review_version for {episode_id} is no longer current", episode_id=episode_id))
            report_row["reason"] = "stale_review_version"
            continue

        status, verdict = snapshot_episode["status"], snapshot_episode["verdict"]
        if status in {"passed", "failed"}:
            expected = "pass" if status == "passed" else "fail"
            if verdict != expected:
                blockers.append(_blocker(
                    "verdict_status_mismatch",
                    f"snapshot status {status} conflicts with verdict {verdict} for {episode_id}",
                    episode_id=episode_id,
                ))
                report_row["reason"] = "verdict_status_mismatch"
                continue
            reviewer = snapshot_episode["reviewed_by"]
            if not _reviewer_name(reviewer):
                blockers.append(_blocker("reviewer_invalid", f"snapshot review for {episode_id} has no valid reviewer", episode_id=episode_id))
                report_row["reason"] = "reviewer_invalid"
                continue
            alias = reviewer_alias(reviewer)
            report_row.update({
                "converted": True,
                "reason": None,
                "reviewer_alias": alias,
            })
            reviews.append({"episode_id": episode_id, "verdict": verdict, "reviewer": alias})
        else:
            reason = _PENDING_REASONS.get(status, "unresolved_status")
            report_row["reason"] = reason

    plan_sha = _sha256(_encode(plan)) if isinstance(plan, dict) else None
    report: dict[str, Any] = {
        "schema": BRIDGE_SCHEMA,
        "status": "blocked" if blockers else "ready",
        "snapshot": {
            "dataset": snapshot.get("dataset") if snapshot else None,
            "catalog_revision": snapshot.get("catalog_revision") if snapshot else None,
            "snapshot_sha256": snapshot.get("snapshot_sha256") if snapshot else None,
            "source_batches": snapshot.get("source_batches") if snapshot else None,
        },
        "plan": {
            "dataset": plan.get("dataset") if plan else None,
            "plan_sha256": plan_sha,
        },
        "mapping_sha256": _sha256(mapping_raw) if mapping_raw else None,
        "reviews_sha256": None,
        "blockers": blockers,
        "samples": sample_reports,
        "counts": {
            "samples": len(sample_reports),
            "reviews": len(reviews),
            "pass": sum(1 for row in reviews if row["verdict"] == "pass"),
            "fail": sum(1 for row in reviews if row["verdict"] == "fail"),
            "pending": len(sample_reports) - len(reviews),
        },
    }
    if blockers:
        _write_json(Path(report_path), report, inputs)
        return report
    if not isinstance(plan, dict):
        raise DatasetError("missing QC plan")
    reviews_payload = {
        "schema": REVIEWS_SCHEMA,
        "plan_sha256": plan_sha,
        "reviews": reviews,
    }
    review_bytes = _write_json(Path(out_path), reviews_payload, inputs)
    report["reviews_sha256"] = "sha256:" + hashlib.sha256(review_bytes).hexdigest()
    _write_json(Path(report_path), report, inputs | {Path(out_path).resolve()})
    return report
