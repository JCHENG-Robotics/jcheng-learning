"""Verify the media references of a projected JCR-MMR-002 episode (pure bytes check).

The projection attaches media-reference metadata (uri/sha256/size) per frame.
Before a conversion consumes them, fetch each unique blob once and verify its
SHA-256/size. Bytes are supplied by a caller-provided fetcher; this module does
not open a device, network or image decoder.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Protocol

from ..errors import DatasetError
from .jcr_mmr_002_projection import ProjectedEpisode


class MediaFetcher(Protocol):
    def fetch(self, uri: str) -> bytes: ...


class LocalMediaFetcher:
    """Fetch plain paths or ``file://`` URIs; a root resolves relative paths."""

    def __init__(self, root: str | Path | None = None) -> None:
        self.root = Path(root).resolve() if root is not None else None

    def fetch(self, uri: str) -> bytes:
        text = str(uri)
        if text.startswith("file://"):
            path = Path(text[len("file://") :])
        elif "://" in text:
            raise DatasetError(f"unsupported media URI scheme: {text}")
        else:
            path = Path(text)
        if not path.is_absolute():
            if self.root is None:
                raise DatasetError(
                    f"relative media path without a root fetcher: {text}"
                )
            path = self.root / path
        try:
            return path.read_bytes()
        except OSError as exc:
            raise DatasetError(f"cannot read media {text}: {exc}") from exc


class MappingMediaFetcher:
    """In-memory fetcher for tests and dry runs."""

    def __init__(self, blobs: dict[str, bytes]) -> None:
        self.blobs = {str(uri): bytes(data) for uri, data in blobs.items()}
        self.calls = 0

    def fetch(self, uri: str) -> bytes:
        self.calls += 1
        try:
            return self.blobs[str(uri)]
        except KeyError as exc:
            raise DatasetError(f"media not available: {uri}") from exc


class CachingMediaFetcher:
    """Fetch each URI once and reuse the bytes (verify + attach share them)."""

    def __init__(self, fetcher: MediaFetcher) -> None:
        self.fetcher = fetcher
        self.cache: dict[str, bytes] = {}
        self.calls = 0

    def fetch(self, uri: str) -> bytes:
        key = str(uri)
        if key not in self.cache:
            self.cache[key] = self.fetcher.fetch(key)
            self.calls += 1
        return self.cache[key]


def collect_media_refs(projected: ProjectedEpisode) -> list[dict[str, Any]]:
    """Unique media references (by sha256, or uri when sha is empty)."""
    unique: dict[str, dict[str, Any]] = {}
    for frame in projected.frames:
        for ref in frame.get("media", {}).values():
            sha = str(ref.get("sha256", ""))
            key = sha or f"uri:{ref.get('uri', '')}"
            entry = unique.setdefault(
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
    return list(unique.values())


def verify_media(
    projected: ProjectedEpisode,
    fetcher: MediaFetcher,
    *,
    require_sha: bool = True,
) -> dict[str, Any]:
    """Fetch each unique media blob once and verify SHA-256/size.

    Raises ``DatasetError`` on a missing blob, a size mismatch or (when
    ``require_sha``) a missing/mismatched SHA-256. Returns a report suitable
    for the conversion record.
    """
    refs = collect_media_refs(projected)
    total = 0
    for ref in refs:
        data = fetcher.fetch(ref["uri"])
        size = len(data)
        if ref["content_size_bytes"] and size != ref["content_size_bytes"]:
            raise DatasetError(
                f"media size mismatch for {ref['uri']}: "
                f"{size} != {ref['content_size_bytes']}"
            )
        digest = hashlib.sha256(data).hexdigest()
        if require_sha:
            if not ref["sha256"]:
                raise DatasetError(f"media has no sha256: {ref['uri']}")
            if digest != ref["sha256"]:
                raise DatasetError(
                    f"media sha256 mismatch for {ref['uri']}: "
                    f"{digest} != {ref['sha256']}"
                )
        ref["bytes"] = size
        ref["computed_sha256"] = digest
        total += size
    return {
        "verified": len(refs),
        "bytes": total,
        "refs": refs,
    }


__all__ = [
    "CachingMediaFetcher",
    "LocalMediaFetcher",
    "MappingMediaFetcher",
    "MediaFetcher",
    "collect_media_refs",
    "verify_media",
]
