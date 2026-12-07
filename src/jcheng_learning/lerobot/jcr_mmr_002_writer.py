"""Write a projected JCR-MMR-002 episode into the native store, with retry records.

This is the writer half of the B3 conversion job:

1. build the conversion pre-flight (``conversion_plan``);
2. refuse to overwrite a target that belongs to another conversion;
3. write into a temporary parent, finalize, atomically rename;
4. leave a ``.conversion.json`` record (started/converted/failed) next to the
   dataset so a retry is idempotent and a failure never corrupts the target.

The sealed episode is read-only. When ``attach_media=True`` and a fetcher is
supplied, the referenced images are decoded and attached to the native frames
(all required profile cameras must be present); otherwise media bytes are only
verified.
"""

from __future__ import annotations

import json
import re
import shutil
import uuid
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..errors import DatasetError
from ..io.hashing import root_hash
from ..native.writer import NativeDatasetWriter
from ..profiles import load_profile
from ..provenance import now_iso, software_block
from .jcr_mmr_002_conversion import conversion_plan
from .jcr_mmr_002_media import CachingMediaFetcher, MediaFetcher, verify_media
from .jcr_mmr_002_projection import ProjectedEpisode, SealedEpisode

RECORD_SCHEMA = "jcheng.jcr-mmr-002.conversion_record.v1"
PROFILE_ID = "jcr-mmr-002"
_ID_CLEAN = re.compile(r"[^a-z0-9._-]+")


@dataclass(frozen=True)
class ConversionResult:
    root: Path
    digest: str
    conversion_id: str
    record_path: Path
    reused: bool


def _safe_episode_id(value: Any) -> str:
    text = _ID_CLEAN.sub("_", str(value or "").strip().lower()).strip("._-")
    text = text[:64]
    if not text:
        text = "ep"
    if not text[0].isalnum():
        text = "ep_" + text
    return text


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _read_record(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetError(f"invalid conversion record: {path}") from exc
    if not isinstance(payload, dict):
        raise DatasetError(f"conversion record must be an object: {path}")
    return payload


def _decode_rgb(data: bytes, where: str) -> np.ndarray:
    try:
        with Image.open(BytesIO(data)) as image:
            return np.asarray(image.convert("RGB"))
    except Exception as exc:
        raise DatasetError(f"cannot decode media {where}: {exc}") from exc


def _outcome(manifest: dict[str, Any]) -> str:
    if "success" not in manifest:
        return "unknown"
    return "success" if bool(manifest.get("success")) else "failure"


def _capture(
    manifest: dict[str, Any],
    *,
    created: str,
    operator_session_id: str | None,
    authorization_ref: str | None,
) -> dict[str, Any]:
    return {
        "method": "jcr-mmr-002-sealed-event",
        "operator_session_id": operator_session_id
        or manifest.get("operator_session_id"),
        "authorization_ref": authorization_ref
        or manifest.get("authorization_ref"),
        "started_at": created,
        "ended_at": created,
    }


def write_sealed_episode(
    sealed: SealedEpisode,
    projected: ProjectedEpisode,
    *,
    out: str | Path,
    profile_id: str = PROFILE_ID,
    fps: int = 25,
    created_at: str | None = None,
    dataset_id: str | None = None,
    operator_session_id: str | None = None,
    authorization_ref: str | None = None,
    license: str = "owner-authorized",
    consent: str = "not-recorded",
    media_fetcher: MediaFetcher | None = None,
    attach_media: bool = False,
) -> ConversionResult:
    """Write one projected episode into ``out/<dataset_id>`` with a retry record.

    A converted target with a matching ``conversion_id`` and root hash is
    reused. A failed/started record may be retried; a target without a matching
    record is protected and raises.
    """
    profile = load_profile(profile_id)
    if profile.id != PROFILE_ID:
        raise DatasetError(
            f"JCR-MMR-002 writer expects the {PROFILE_ID} profile, got {profile.id!r}"
        )
    if attach_media and media_fetcher is None:
        raise DatasetError("attach_media requires media_fetcher")
    fetcher = CachingMediaFetcher(media_fetcher) if media_fetcher is not None else None
    plan = conversion_plan(sealed, projected, repo_id=profile.id)
    conversion_id = str(plan["conversion_id"])
    safe_id = dataset_id or f"jcr-mmr-002-{conversion_id[:12]}"
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / safe_id
    record_path = out_dir / f"{safe_id}.conversion.json"
    created = created_at or now_iso()
    operator_session_id = (
        operator_session_id
        or sealed.manifest.get("operator_session_id")
        or "jcr-mmr-002-sealed-conversion"
    )
    authorization_ref = (
        authorization_ref
        or sealed.manifest.get("authorization_ref")
        or "JCR-MMR-002 sealed episode (owner-authorized)"
    )

    if record_path.is_file():
        record = _read_record(record_path)
        if record.get("conversion_id") != conversion_id:
            raise DatasetError(
                "conversion record belongs to another conversion; refusing to overwrite"
            )
        state = str(record.get("state", ""))
        if state == "converted":
            if not target.is_dir():
                raise DatasetError("converted record but the dataset directory is missing")
            digest = root_hash(target)
            if record.get("root_hash") != digest:
                raise DatasetError("converted target hash does not match its record")
            return ConversionResult(
                target, digest, conversion_id, record_path, reused=True
            )
        if target.exists():
            if not target.is_dir():
                raise DatasetError(f"conversion target is not a directory: {target}")
            shutil.rmtree(target)
    elif target.exists():
        raise DatasetError(
            f"target exists without a conversion record; refusing to overwrite: {target}"
        )

    frame_values = projected.frames
    if not frame_values:
        raise DatasetError("projection has no frames")
    task = str(frame_values[0].get("task") or "jcr-mmr-002 sealed episode")
    episode_id = _safe_episode_id(sealed.manifest.get("episode_id") or safe_id)
    temporary_parent = out_dir / f".{safe_id}.partial-{uuid.uuid4().hex}"
    temporary_parent.mkdir(parents=True)
    record: dict[str, Any] = {
        "schema": RECORD_SCHEMA,
        "conversion_id": conversion_id,
        "state": "started",
        "dataset_id": safe_id,
        "root": str(target),
        "updated_at": now_iso(),
        "plan": plan,
    }
    _atomic_json(record_path, record)
    media_verification = None
    try:
        if fetcher is not None:
            media_verification = verify_media(projected, fetcher)
        writer = NativeDatasetWriter(
            temporary_parent,
            safe_id,
            "own-real",
            profile,
            fps=fps,
            created_at=created,
            clock_source="monotonic",
            state_truth="commanded",
            truth_source="command_cache",
            operator_session_id=operator_session_id,
            capture=_capture(
                sealed.manifest,
                created=created,
                operator_session_id=operator_session_id,
                authorization_ref=authorization_ref,
            ),
            calibration=[
                {
                    "kind": "joint_envelope",
                    "source": "JCR-MMR-002 7+7+2 sealed episode; profile envelope",
                    "units": "rad",
                },
                {
                    "kind": "gripper",
                    "space": "normalized",
                    "min": 0.0,
                    "max": 1.0,
                    "stroke_m": None,
                    "source": "JCR-MMR-002 sealed event opening",
                },
            ],
            license_block={
                "dataset": license,
                "consent": consent,
                "redistribution": "none",
            },
            origin={
                "kind": "jcr-mmr-002-sealed-episode",
                "public": False,
                "source_path": str(sealed.path),
                "episode_id": str(sealed.manifest.get("episode_id", "")),
                "events_sha256": plan["source"]["events_sha256"],
                "manifest_sha256": plan["source"]["manifest_sha256"],
            },
            software=software_block(),
            upstream={
                "repo_id": "local/jcr-mmr-002-sealed",
                "revision": plan["source"]["events_sha256"],
                "source_path": str(sealed.path),
            },
            transformations=[
                {
                    "tool": "jcheng-dataset",
                    "version": software_block()["jcheng_learning"],
                    "at": created,
                    "operation": "project-jcr-mmr-002-sealed-episode",
                    "input": {
                        "events_sha256": plan["source"]["events_sha256"],
                        "manifest_sha256": plan["source"]["manifest_sha256"],
                    },
                    "params": {
                        "conversion_id": conversion_id,
                        "state_order": plan["features"]["state"]["names"],
                        "action_order": plan["features"]["action"]["names"],
                    },
                }
            ],
            include_images=attach_media,
        )
        writer.begin_episode(
            episode_id,
            task,
            outcome=_outcome(sealed.manifest),
            start_ns=int(frame_values[0]["timestamp_ns"]),
        )
        command_seen = False
        for frame in frame_values:
            source = frame.get("action_source")
            action = list(frame["action"])
            if source == "command":
                command_seen = True
            elif not command_seen:
                # Before the first admitted command the projected action is
                # zero (hold); the native profile requires in-envelope
                # values, so the measured state is the effective action.
                action = list(frame["state"])
                if frame.get("gripper_action_source") == "teleop_hand_input":
                    action[7] = frame["action"][7]
                    action[15] = frame["action"][15]
            images = None
            if attach_media:
                images = {}
                for camera, ref in frame.get("media", {}).items():
                    data = fetcher.fetch(ref["uri"])
                    images[camera] = (
                        _decode_rgb(data, ref["uri"]),
                        int(ref["capture_timestamp_ns"]),
                    )
            writer.add_frame(
                t_ns=int(frame["timestamp_ns"]),
                state=frame["state"],
                action=action,
                images=images,
                truth="commanded",
            )
        writer.end_episode()
        digest = writer.finalize()
        temporary_root = temporary_parent / safe_id
        temporary_root.rename(target)
        shutil.rmtree(temporary_parent, ignore_errors=True)
    except Exception as exc:
        shutil.rmtree(temporary_parent, ignore_errors=True)
        record.update(
            state="failed",
            error=f"{type(exc).__name__}: {exc}",
            updated_at=now_iso(),
        )
        _atomic_json(record_path, record)
        raise
    record.update(
        state="converted",
        digest=digest,
        root_hash=root_hash(target),
        media_verification=media_verification,
        attach_media=bool(attach_media),
        updated_at=now_iso(),
    )
    _atomic_json(record_path, record)
    return ConversionResult(target, digest, conversion_id, record_path, reused=False)


__all__ = ["ConversionResult", "RECORD_SCHEMA", "write_sealed_episode"]
