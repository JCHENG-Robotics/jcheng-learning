"""Offline sampling, operator review, and selection for native datasets."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from dataclasses import dataclass
from heapq import nsmallest
from pathlib import Path
from typing import Any

from .errors import DatasetError
from .io.hashing import root_hash
from .io.paths import resolve_member
from .validate import validate_dataset

PLAN_SCHEMA = "jcheng.dataset-qc-plan.v1"
REVIEWS_SCHEMA = "jcheng.dataset-qc-reviews.v1"
DECISION_SCHEMA = "jcheng.dataset-qc-decision.v1"


@dataclass(frozen=True)
class QCSelection:
    episode_ids: tuple[str, ...]
    sha256: str


def _encode(payload: dict[str, Any]) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def _sha256(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON member")
    return result


def _read_artifact(path: Path) -> tuple[dict[str, Any], bytes]:
    try:
        raw = path.read_bytes()
        payload = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object)
        if not isinstance(payload, dict):
            raise ValueError("expected a JSON object")
        _encode(payload)  # Reject non-finite JSON numbers before comparing artifacts.
    except (OSError, ValueError, RecursionError) as exc:
        raise DatasetError(f"invalid QC artifact {path}: {exc}") from exc
    return payload, raw


def _write_artifact(source: Path, path: Path, payload: dict[str, Any]) -> None:
    try:
        if path.resolve().is_relative_to(source.resolve()):
            raise DatasetError("QC output must be outside the native dataset")
        parent = path.parent.resolve()
        parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".dataset-qc-", dir=parent) as staging:
            temp = Path(staging) / "artifact.json"
            temp.write_bytes(_encode(payload))
            os.link(temp, parent / path.name)
    except FileExistsError as exc:
        raise DatasetError(f"QC output already exists: {path}") from exc
    except (OSError, RuntimeError) as exc:
        raise DatasetError(f"cannot write QC artifact {path}: {exc}") from exc


def validate_qc_source(source: Path) -> dict[str, Any]:
    """Run the native checks against a stable snapshot for QC."""
    try:
        for name in ("dataset.yaml", "provenance.json", "SHA256SUMS"):
            resolve_member(source, name)
        before = "sha256:" + root_hash(source)
        report = validate_dataset(source).to_dict()
        if before != report["dataset"]["root_sha256"] or before != "sha256:" + root_hash(source):
            raise DatasetError("dataset content root changed during QC validation")
    except (OSError, ValueError, TypeError, AttributeError, KeyError, OverflowError) as exc:
        raise DatasetError(f"cannot validate QC dataset {source}: {exc}") from exc
    return report


def _build_plan(
    report: dict[str, Any], *, sample_size: int, max_failure_percent: int
) -> dict[str, Any]:
    summary = report["summary"]
    if summary["usable_for_training"] is not True:
        raise DatasetError(f"automatic dataset validation did not pass ({summary['result']})")
    if type(max_failure_percent) is not int or not 0 <= max_failure_percent <= 100:
        raise DatasetError("maximum failure percent must be an integer from 0 to 100")
    episodes = report["episodes"]
    if type(sample_size) is not int or not 1 <= sample_size <= len(episodes):
        raise DatasetError(f"sample size must be an integer from 1 to {len(episodes)}")

    dataset = report["dataset"]
    content_root = dataset["root_sha256"]
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", content_root):
        raise DatasetError("automatic dataset validation reported no valid content root")

    def rank(episode: dict[str, Any]) -> tuple[str, str]:
        episode_id = episode["id"]
        return _sha256(f"{content_root}\n{episode_id}".encode()), episode_id

    return {
        "schema": PLAN_SCHEMA,
        "dataset": {"id": dataset["id"], "root_sha256": content_root},
        "policy": {"sample_size": sample_size, "max_failure_percent": max_failure_percent},
        "sample": [
            {"episode_id": episode["id"], "episode_digest": episode["digest"]}
            for episode in nsmallest(sample_size, episodes, key=rank)
        ],
    }


def _verify_plan(plan: Any, report: dict[str, Any]) -> None:
    if not isinstance(plan, dict) or plan.get("schema") != PLAN_SCHEMA:
        raise DatasetError("expected a dataset QC plan")
    policy = plan.get("policy")
    if not isinstance(policy, dict):
        raise DatasetError("invalid dataset QC policy")
    expected = _build_plan(
        report,
        sample_size=policy.get("sample_size"),
        max_failure_percent=policy.get("max_failure_percent"),
    )
    if _encode(plan) != _encode(expected):
        raise DatasetError("QC plan does not match this dataset and deterministic sample")


def _decide(plan: dict[str, Any], receipts: Any) -> dict[str, Any]:
    plan_sha256 = _sha256(_encode(plan))
    if (
        not isinstance(receipts, dict)
        or receipts.keys() != {"schema", "plan_sha256", "reviews"}
        or receipts["schema"] != REVIEWS_SCHEMA
        or receipts["plan_sha256"] != plan_sha256
        or not isinstance(receipts["reviews"], list)
    ):
        raise DatasetError("QC reviews must reference the exact QC plan SHA-256")

    sample_ids = [entry["episode_id"] for entry in plan["sample"]]
    sample_set = set(sample_ids)
    reviews = {}
    for receipt in receipts["reviews"]:
        if not isinstance(receipt, dict) or receipt.keys() != {"episode_id", "verdict", "reviewer"}:
            raise DatasetError("each QC review needs an episode_id, verdict and reviewer")
        episode_id = receipt["episode_id"]
        if not isinstance(episode_id, str) or episode_id not in sample_set:
            raise DatasetError("QC review refers to an episode outside the sample")
        if episode_id in reviews:
            raise DatasetError(f"duplicate QC review for {episode_id}")
        reviewer = receipt["reviewer"]
        if (
            receipt["verdict"] not in ("pass", "fail")
            or not isinstance(reviewer, str)
            or not (0 < len(reviewer) <= 128 and reviewer == reviewer.strip() and reviewer.isprintable())
        ):
            raise DatasetError(f"invalid verdict or reviewer for {episode_id}")
        reviews[episode_id] = receipt

    ordered_reviews = [reviews[episode_id] for episode_id in sample_ids if episode_id in reviews]
    missing = len(sample_ids) - len(ordered_reviews)
    passing_ids = [
        receipt["episode_id"] for receipt in ordered_reviews if receipt["verdict"] == "pass"
    ]
    passed = len(passing_ids)
    failed = len(ordered_reviews) - passed
    if missing:
        status, reason = "pending_reviews", "missing_reviews"
    elif failed * 100 > len(sample_ids) * plan["policy"]["max_failure_percent"]:
        status, reason = "rejected", "failure_threshold_exceeded"
    elif not passed:
        status, reason = "rejected", "no_passing_episodes"
    else:
        status, reason = "approved", "review_complete"

    return {
        "schema": DECISION_SCHEMA,
        "plan": plan,
        "plan_sha256": plan_sha256,
        "status": status,
        "reason": reason,
        "counts": {"passed": passed, "failed": failed, "missing": missing},
        "reviews": ordered_reviews,
        "episode_ids": passing_ids if status == "approved" else [],
    }


def write_qc_plan(
    source: Path, out: Path, *, sample_size: int, max_failure_percent: int
) -> None:
    plan = _build_plan(
        validate_qc_source(source), sample_size=sample_size, max_failure_percent=max_failure_percent
    )
    _write_artifact(source, out, plan)


def write_qc_decision(source: Path, plan_path: Path, reviews_path: Path, out: Path) -> str:
    plan, raw = _read_artifact(plan_path)
    if raw != _encode(plan):
        raise DatasetError("QC plan bytes must match the original plan artifact")
    receipts, _ = _read_artifact(reviews_path)
    _verify_plan(plan, validate_qc_source(source))
    decision = _decide(plan, receipts)
    _write_artifact(source, out, decision)
    return decision["status"]


def load_qc_selection(
    path: Path, *, dataset_id: str, root_sha256: str, report: dict[str, Any]
) -> QCSelection:
    """Verify the local decision against the caller's fresh native quality report."""
    decision, raw = _read_artifact(path)
    if decision.get("schema") != DECISION_SCHEMA:
        raise DatasetError("expected a dataset QC decision")
    dataset = report["dataset"]
    if dataset["id"] != dataset_id or dataset["root_sha256"] != root_sha256:
        raise DatasetError("QC validation reported a different dataset snapshot")
    plan = decision.get("plan")
    _verify_plan(plan, report)
    expected = _decide(plan, {
        "schema": REVIEWS_SCHEMA,
        "plan_sha256": decision.get("plan_sha256"),
        "reviews": decision.get("reviews"),
    })
    if _encode(decision) != _encode(expected) or expected["status"] != "approved":
        raise DatasetError("QC decision must match its reviews and approve a nonempty selection")
    return QCSelection(tuple(expected["episode_ids"]), _sha256(raw))
