"""Conversion pre-flight for projected JCR-MMR-002 episodes (pure).

The retryable dataset conversion needs a stable identity and a validated frame
set before it writes anything. This module provides:

- ``validate_projection`` — frames are contiguous, 16-D, finite, monotonic in
  time, with a known action source and complete media references;
- ``projection_digest`` — deterministic SHA-256 of frames + sidecar;
- ``conversion_plan`` — episode identity, source hashes, feature names, media
  requirements and a deterministic ``conversion_id``.

It does not write a dataset or fetch media bytes. B3
``datasets/jcr-mmr-002/conversion.py`` is the reference for the retry/protection job.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

from ..jcr_mmr_002_order import ECOSYSTEM_ACTION_FIELDS, JCR_MMR_002_DIM
from .jcr_mmr_002_projection import ProjectedEpisode, SealedEpisode

_ACTION_SOURCES = {"command", "hold", "none", "teleop_hand_input"}
_PLAN_SCHEMA = "jcheng.jcr-mmr-002.conversion_plan.v1"


def _canonical(payload: Any) -> bytes:
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    try:
        return _sha256(path.read_bytes())
    except OSError as exc:
        raise ValueError(f"cannot read {path}") from exc


def projection_digest(projected: ProjectedEpisode) -> str:
    """Stable SHA-256 over the projected frames and sidecar."""
    return _sha256(_canonical({"frames": projected.frames, "sidecar": projected.sidecar}))


def _vector(value: Any, where: str) -> list[float]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{where} must be a list")
    if len(value) != JCR_MMR_002_DIM:
        raise ValueError(f"{where} must be {JCR_MMR_002_DIM}-D, got {len(value)}")
    out = [float(item) for item in value]
    if any(not math.isfinite(item) for item in out):
        raise ValueError(f"{where} contains a non-finite value")
    return out


def validate_projection(
    projected: ProjectedEpisode,
    *,
    require_media_sha: bool = True,
) -> dict[str, Any]:
    """Validate projected frames; return frame/media/camera counts.

    Raises ``ValueError`` on a non-16-D or non-finite vector, a non-monotonic
    timestamp, a duplicate/missing frame index, an unknown action source, an
    incomplete media reference, or a sidecar order mismatch.
    """
    frames = projected.frames
    if not frames:
        raise ValueError("projection has no frames")
    sidecar = projected.sidecar
    expected_order = list(ECOSYSTEM_ACTION_FIELDS)
    if sidecar.get("state_order") != expected_order:
        raise ValueError("sidecar state_order does not match the ecosystem order")
    if sidecar.get("action_order") != expected_order:
        raise ValueError("sidecar action_order does not match the ecosystem order")

    media: dict[str, dict[str, Any]] = {}
    cameras: set[str] = set()
    previous_ts = None
    for index, frame in enumerate(frames):
        if frame.get("frame_index") != index:
            raise ValueError(f"frame {index}: frame_index mismatch")
        timestamp_ns = frame.get("timestamp_ns")
        if not isinstance(timestamp_ns, int) or isinstance(timestamp_ns, bool):
            raise ValueError(f"frame {index}: timestamp_ns must be an int")
        if timestamp_ns < 0:
            raise ValueError(f"frame {index}: timestamp_ns must be non-negative")
        if previous_ts is not None and timestamp_ns < previous_ts:
            raise ValueError(f"frame {index}: timestamps are not monotonic")
        previous_ts = timestamp_ns
        _vector(frame.get("state"), f"frame {index} state")
        _vector(frame.get("action"), f"frame {index} action")
        source = frame.get("action_source")
        if source not in _ACTION_SOURCES:
            raise ValueError(f"frame {index}: unknown action_source {source!r}")
        refs = frame.get("media")
        if not isinstance(refs, dict):
            raise ValueError(f"frame {index}: media must be a mapping")
        for role, ref in refs.items():
            if not isinstance(ref, dict):
                raise ValueError(f"frame {index}: media {role!r} must be a mapping")
            if not ref.get("sensor_id") or not ref.get("uri"):
                raise ValueError(
                    f"frame {index}: media {role!r} missing sensor_id/uri"
                )
            timestamp_ns = ref.get("capture_timestamp_ns")
            if (
                not isinstance(timestamp_ns, int)
                or isinstance(timestamp_ns, bool)
                or timestamp_ns < 0
            ):
                raise ValueError(
                    f"frame {index}: media {role!r} missing/invalid capture_timestamp_ns"
                )
            sha = str(ref.get("sha256", ""))
            if require_media_sha and not sha:
                raise ValueError(f"frame {index}: media {role!r} missing sha256")
            key = sha or f"uri:{ref['uri']}"
            entry = media.setdefault(
                key,
                {
                    "sensor_id": str(ref.get("sensor_id", "")),
                    "sha256": sha,
                    "uri": str(ref.get("uri", "")),
                    "content_size_bytes": int(ref.get("content_size_bytes", 0)),
                    "frames": 0,
                },
            )
            entry["frames"] += 1
            cameras.add(str(role))
    return {
        "frames": len(frames),
        "media": len(media),
        "cameras": sorted(cameras),
    }


def conversion_plan(
    sealed: SealedEpisode,
    projected: ProjectedEpisode,
    *,
    repo_id: str,
    require_media_sha: bool = True,
) -> dict[str, Any]:
    """Build a deterministic conversion plan (no writes).

    ``conversion_id`` is derived from ``episode_id``, the sealed events SHA-256
    and ``repo_id``; the same episode converted to the same repository keeps
    the identity, while a changed event stream changes it.
    """
    if not str(repo_id):
        raise ValueError("repo_id is required")
    report = validate_projection(projected, require_media_sha=require_media_sha)
    episode_id = str(sealed.manifest.get("episode_id", ""))
    if not episode_id:
        raise ValueError("manifest has no episode_id")
    manifest_sha = _sha256_file(sealed.path / "manifest.json")
    events_sha = _sha256_file(sealed.path / "events.jsonl")
    projection_sha = projection_digest(projected)
    conversion_id = _sha256(
        f"{episode_id}\n{events_sha}\n{repo_id}".encode("utf-8")
    )

    media: dict[str, dict[str, Any]] = {}
    for frame in projected.frames:
        for ref in frame.get("media", {}).values():
            sha = str(ref.get("sha256", ""))
            key = sha or f"uri:{ref.get('uri', '')}"
            entry = media.setdefault(
                key,
                {
                    "sensor_id": str(ref.get("sensor_id", "")),
                    "sha256": sha,
                    "uri": str(ref.get("uri", "")),
                    "content_size_bytes": int(ref.get("content_size_bytes", 0)),
                    "frames": 0,
                },
            )
            entry["frames"] += 1

    first_ns = int(projected.frames[0]["timestamp_ns"])
    last_ns = int(projected.frames[-1]["timestamp_ns"])
    return {
        "schema": _PLAN_SCHEMA,
        "conversion_id": conversion_id,
        "repo_id": str(repo_id),
        "episode": {
            "episode_id": episode_id,
            "task_id": sealed.manifest.get("task_id", ""),
            "success": bool(sealed.manifest.get("success", False)),
            "qualified": bool(sealed.manifest.get("qualified", False)),
            "outcome": sealed.manifest.get("outcome", ""),
        },
        "source": {
            "path": str(sealed.path),
            "manifest_sha256": manifest_sha,
            "events_sha256": events_sha,
            "projection_sha256": projection_sha,
        },
        "features": {
            "state": {
                "shape": [JCR_MMR_002_DIM],
                "dtype": "float32",
                "names": list(ECOSYSTEM_ACTION_FIELDS),
            },
            "action": {
                "shape": [JCR_MMR_002_DIM],
                "dtype": "float32",
                "names": list(ECOSYSTEM_ACTION_FIELDS),
            },
        },
        "frames": {
            "count": report["frames"],
            "first_timestamp_ns": first_ns,
            "last_timestamp_ns": last_ns,
            "duration_s": (last_ns - first_ns) / 1_000_000_000.0,
        },
        "media": {
            "cameras": report["cameras"],
            "unique": list(media.values()),
            "total_bytes": sum(item["content_size_bytes"] for item in media.values()),
        },
    }


__all__ = [
    "conversion_plan",
    "projection_digest",
    "validate_projection",
]
