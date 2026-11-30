"""Model artifact verification for the inference core.

The artifact is a ``pretrained_model`` directory (or its ``model.safetensors``
file) whose SHA-256 is pinned in a policy card. Verification is fail-closed: a
missing file, a malformed expected hash or a mismatch refuses startup; there is
no fallback model.

Hashing a 906 MB weight file once at startup is intentional. The runtime loads
the weights only after ``ModelArtifact.open`` succeeds.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from ..errors import InferenceRefused
from ..io.hashing import file_sha256
from .models import ARTIFACT_HASH_INVALID, ARTIFACT_MISMATCH, ARTIFACT_MISSING

_HEX = re.compile(r"^[0-9a-f]{64}$")


def _normalize_hash(value: str) -> str:
    text = str(value or "").strip().lower()
    if text.startswith("sha256:"):
        text = text[len("sha256:") :]
    if not _HEX.match(text):
        raise InferenceRefused(
            ARTIFACT_HASH_INVALID, "expected hash must be 64 hex characters"
        )
    return text


@dataclass(frozen=True)
class ModelArtifact:
    path: Path
    sha256: str

    @classmethod
    def open(cls, path: str | Path, expected_sha256: str) -> "ModelArtifact":
        candidate = Path(path)
        weights = (
            candidate / "model.safetensors"
            if candidate.is_dir()
            else candidate
        )
        if not weights.is_file():
            raise InferenceRefused(
                ARTIFACT_MISSING, f"weights file not found: {weights}"
            )
        expected = _normalize_hash(expected_sha256)
        actual = file_sha256(weights)
        if actual != expected:
            raise InferenceRefused(
                ARTIFACT_MISMATCH, f"expected {expected}, got {actual}"
            )
        return cls(path=candidate, sha256=f"sha256:{actual}")


__all__ = ["ModelArtifact"]
