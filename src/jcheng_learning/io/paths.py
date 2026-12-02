"""Path-boundary checks for untrusted dataset member references.

The dataset root is trusted configuration. Member references from
``dataset.yaml``, episode metadata, frame JSONL and ``SHA256SUMS`` are not:
they must stay inside the directory they are resolved against. The same
rules are used by the native reader, the hashing helpers and the validator so
a member cannot be legal for one reader and an escape for another.

Threat model: the dataset tree may contain malicious paths. A local writer
that can replace a checked file with a symlink between the check and the open
is outside the offline threat model; that residual TOCTOU limit is documented
in the T06 report. Symlinks are rejected at every component to keep the
static case unambiguous.
"""

from __future__ import annotations

from pathlib import Path

from ..errors import DatasetError


def safe_component(value: str, what: str = "dataset identifier") -> str:
    """Validate one directory-name component (episode id, camera name)."""

    text = str(value)
    if not text or text in (".", ".."):
        raise DatasetError(f"{what} is empty or not a single path component")
    if "\x00" in text or "/" in text or "\\" in text:
        raise DatasetError(f"{what} is not a single path component: {text!r}")
    return text


def validate_member_ref(ref: str) -> str:
    """Validate a relative member path without touching the filesystem."""

    text = str(ref)
    if not text:
        raise DatasetError("dataset member path is empty")
    if "\x00" in text:
        raise DatasetError("dataset member path contains a NUL byte")
    if "\\" in text:
        raise DatasetError("dataset member path must use '/'")
    candidate = Path(text)
    if candidate.is_absolute():
        raise DatasetError("dataset member path must be relative")
    parts = candidate.parts
    if not parts or any(part in ("", ".", "..") for part in parts):
        raise DatasetError("dataset member path is not a normalized relative path")
    if candidate.as_posix() != text:
        raise DatasetError("dataset member path is not a normalized relative path")
    return text


def resolve_member(base: Path, *parts: str) -> Path:
    """Resolve a member under *base* without allowing an escape or symlink.

    The returned path is canonical and is guaranteed to be *base* itself or a
    descendant. Existing symlink components are rejected rather than followed.
    """

    base_path = Path(base)
    try:
        base_resolved = base_path.resolve(strict=True)
    except OSError as exc:
        raise DatasetError(f"dataset directory is unavailable: {base_path}") from exc
    if not base_resolved.is_dir():
        raise DatasetError(f"dataset directory is not a directory: {base_path}")

    for part in parts:
        validate_member_ref(part)

    current = base_resolved
    components: list[str] = []
    for part in parts:
        components.extend(Path(part).parts)
    for component in components:
        current = current / component
        try:
            if current.is_symlink():
                raise DatasetError(
                    "dataset member path contains a symlink: " + "/".join(parts)
                )
        except OSError as exc:
            raise DatasetError(
                "dataset member path cannot be inspected: " + "/".join(parts)
            ) from exc

    try:
        resolved = base_resolved.joinpath(*parts).resolve(strict=False)
    except OSError as exc:
        raise DatasetError(
            "dataset member path cannot be resolved: " + "/".join(parts)
        ) from exc
    if resolved != base_resolved and base_resolved not in resolved.parents:
        raise DatasetError(
            "dataset member path escapes its dataset directory: " + "/".join(parts)
        )
    return resolved
