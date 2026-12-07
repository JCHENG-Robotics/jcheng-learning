"""Import the legacy JCR-MMR-002 dual-arm LeRobot v3 exports into ``jcheng.dataset.v1``.

The 2026-08/09 ``olddatasets/`` corpus has two naming/layout variants:

* ``0813-120-fix``:  ``robot_arm.arm_left_joint_01`` ...,
  interleaved ``L7, LG, R7, RG``;
* ``0814`` onwards:  ``robot_arm.left_arm_joint_1`` ...,
  grouped ``L7, R7, LG, RG``.

Both are normalised by semantic name (never by column index) into the
``jcr-mmr-002`` profile order ``L7, LG, R7, RG``.  Grippers are normalized
0..1; the legacy exporter did not record a metric stroke, so they are declared
as normalized prismatic joints rather than metres.

Truth is deliberately ``commanded`` / ``command_cache``: the legacy
``observation.state`` is robot-reported joint feedback merged by
``Convert_to_LerobotDataset`` and was not independently measured.
"""

from __future__ import annotations

import ast
import hashlib
import re
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from ..errors import DatasetError
from ..native.writer import NativeDatasetWriter
from ..profiles import Profile, load_profile
from ..provenance import now_iso, software_block
from .own_real import _VideoFrameReader, _episode_video_rows, _video_path
from .v3_reader import LeRobotV3Reader

SOURCE_CLASS = "own-real"
TRUTH = "commanded"
TRUTH_SOURCE = "command_cache"
_CAMERA_PREFIX = "observation.images."

# The leaf name after the last "." is matched.  Covered forms:
#   arm_left_joint_01 / arm_right_joint_02          (0813/0815)
#   left_arm_joint_1 / right_arm_joint_7            (0814+)
#   teleop_arm_left_joint_01 / teleop_arm_right_... (action side)
#   left_arm_joint_1.pos / left_gripper.pos         (B3 lerobot-jcr-mmr-002)
_ARM_RE = re.compile(
    r"^(?:(?:teleop|robot)_arm_)?(?:arm_)?(left|right)(?:_arm)?_joint_?0*(\d+)$"
)
_GRIPPER_RE = re.compile(r"^(left|right)_gripper$")


def _task_text(value: object) -> str:
    """The legacy meta/episodes ``tasks`` cell is a stringified Python list."""
    if isinstance(value, (list, tuple)):
        text = str(value[0]) if value else ""
    else:
        text = str(value)
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, (list, tuple)) and parsed:
                text = str(parsed[0])
        except (ValueError, SyntaxError):
            pass
    text = text.strip()
    return text or "legacy jcr-mmr-002 episode"


def _semantic_name(name: str) -> str:
    raw = str(name).strip().removesuffix(".pos")
    leaf = raw.split(".")[-1].strip()
    match = _ARM_RE.match(leaf)
    if match:
        side, number = match.group(1), int(match.group(2))
        if not 1 <= number <= 7:
            raise DatasetError(f"joint number out of range in {name!r}")
        return f"{side}_joint{number}"
    match = _GRIPPER_RE.match(leaf)
    if match:
        return f"{match.group(1)}_gripper"
    raise DatasetError(f"cannot map legacy joint name {name!r}")


def _indices(names: Iterable[str], target: tuple[str, ...], where: str) -> list[int]:
    mapped = [_semantic_name(name) for name in names]
    if len(mapped) != len(set(mapped)):
        raise DatasetError(f"{where}: duplicate semantic names {mapped}")
    missing = sorted(set(target) - set(mapped))
    extra = sorted(set(mapped) - set(target))
    if missing or extra:
        raise DatasetError(
            f"{where}: names differ from profile {target}: missing={missing} extra={extra}"
        )
    return [mapped.index(name) for name in target]


def _check_envelope(values: list[float], profile: Profile, where: str) -> None:
    joints = {joint.name: joint for joint in profile.joints}
    for name, value in zip(profile.state_space().names, values):
        joint = joints.get(name)
        if joint is None or joint.lower is None or joint.upper is None:
            continue
        if value < joint.lower - 1e-6 or value > joint.upper + 1e-6:
            raise DatasetError(
                f"{where}: {name}={value:.6f} outside profile envelope "
                f"[{joint.lower}, {joint.upper}]"
            )


def _source_digest(source: Path) -> dict[str, Any]:
    """Hash the small meta/data files; list videos by size (hash separately)."""
    files: list[dict[str, Any]] = []
    aggregate = hashlib.sha256()
    for root_name in ("meta", "data"):
        for path in sorted((source / root_name).rglob("*")):
            if not path.is_file():
                continue
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(8 << 20), b""):
                    digest.update(chunk)
            rel = path.relative_to(source).as_posix()
            files.append({"path": rel, "sha256": digest.hexdigest(), "bytes": path.stat().st_size})
            aggregate.update(rel.encode("utf-8"))
            aggregate.update(digest.digest())
    videos = [
        {"path": path.relative_to(source).as_posix(), "bytes": path.stat().st_size}
        for path in sorted((source / "videos").rglob("*.mp4"))
        if path.is_file()
    ]
    return {
        "meta_data_files": files,
        "meta_data_sha256": aggregate.hexdigest(),
        "videos": videos,
    }


def _parse_episode_selection(selection: str | None) -> set[int] | None:
    if selection is None or not selection.strip():
        return None
    result: set[int] = set()
    for token in selection.split(","):
        token = token.strip()
        if not token:
            continue
        if "-" in token:
            low, high = token.split("-", 1)
            result.update(range(int(low), int(high) + 1))
        else:
            result.add(int(token))
    return result


def import_legacy_dualarm_v3(
    *,
    source: Path,
    out: Path,
    profile_id: str = "jcr-mmr-002",
    dataset_id: str | None = None,
    include_images: bool = False,
    dedup_images: bool = False,
    drop_startup_frames: int = 0,
    episodes: str | None = None,
    max_episodes: int | None = None,
    task_override: str | None = None,
    operator_session_id: str = "legacy-dualarm-2026-08",
    authorization_ref: str = "A17-olddatasets-2026-12-02",
    catalog_dataset_id: str | None = None,
    origin_catalog: str = "phase0-audit/A17-olddatasets-2026-12-02/catalog.yaml",
    source_revision: str | None = None,
    calibration_source: str = (
        "Ti5 hardware.conf soft limits union observed 2026-08 teleop envelope (A17)"
    ),
    license: str = "owner-authorized",
    consent: str = "not-recorded",
    created_at: str | None = None,
) -> tuple[Path, str]:
    source = Path(source)
    reader = LeRobotV3Reader(source)
    profile = load_profile(profile_id)
    if profile.id != "jcr-mmr-002":
        raise DatasetError(
            f"legacy JCR-MMR-002 import expects the jcr-mmr-002 profile, got {profile.id!r}"
        )
    if not reader.state_names or not reader.action_names:
        raise DatasetError("source dataset has no state/action names")
    state_order = _indices(reader.state_names, profile.state_space().names, "state")
    action_order = _indices(reader.action_names, profile.action_space().names, "action")

    if drop_startup_frames < 0:
        raise DatasetError("drop_startup_frames must be >= 0")
    if include_images:
        if not reader.video_keys:
            raise DatasetError("source has no video features")
        if reader.image_keys:
            raise DatasetError("embedded image features are not supported")
        for camera in profile.cameras:
            if f"{_CAMERA_PREFIX}{camera.key}" not in reader.video_keys:
                raise DatasetError(f"profile camera {camera.key!r} has no matching video feature")
        video_rows = _episode_video_rows(source)
    else:
        video_rows = {}

    selected = _parse_episode_selection(episodes)
    created = created_at or now_iso()
    safe_id = dataset_id or f"own-real-{profile.id}-{created[:10]}-000001"
    digest = _source_digest(source)

    writer = NativeDatasetWriter(
        out,
        safe_id,
        SOURCE_CLASS,
        profile,
        fps=reader.fps,
        created_at=created,
        clock_source="lerobot",
        state_truth=TRUTH,
        truth_source=TRUTH_SOURCE,
        operator_session_id=operator_session_id,
        capture={
            "method": "legacy-teleop-export",
            "operator_session_id": operator_session_id,
            "authorization_ref": authorization_ref,
            "started_at": created,
            "ended_at": created,
        },
        calibration=[
            {
                "kind": "joint_envelope",
                "source": calibration_source,
                "units": "rad",
            },
            {
                "kind": "gripper",
                "space": "normalized",
                "min": 0.0,
                "max": 1.0,
                "stroke_m": None,
                "source": "Convert_to_LerobotDataset",
            },
        ],
        license_block={
            "dataset": license,
            "consent": consent,
            "redistribution": "none",
        },
        origin={
            "kind": "legacy-teleop-export",
            "public": False,
            "tool": "Convert_to_LerobotDataset",
            "source_path": str(source),
            "catalog_dataset_id": catalog_dataset_id or source.name,
            "catalog": origin_catalog,
        },
        software=software_block(),
        upstream={
            "repo_id": "local/jcr-mmr-002-legacy",
            "revision": source_revision or f"a17-{source.name}",
            "source_path": str(source),
            "files_sha256": digest["meta_data_sha256"],
            "meta_data_files": digest["meta_data_files"],
            "videos": digest["videos"],
        },
        transformations=[
            {
                "tool": "jcheng-dataset",
                "version": software_block()["jcheng_learning"],
                "at": created,
                "operation": "import-legacy-dualarm-lerobot-v3",
                "input": {"meta_data_sha256": digest["meta_data_sha256"]},
                "params": {
                    "profile": profile.id,
                    "state_order": state_order,
                    "action_order": action_order,
                    "include_images": include_images,
                    "dedup_images": dedup_images,
                    "drop_startup_frames": drop_startup_frames,
                    "episodes": episodes,
                    "truth": TRUTH,
                },
            }
        ],
        include_images=include_images,
    )

    video_readers: dict[tuple[str, int, int], _VideoFrameReader] = {}
    cursor_ns = 1_000_000_000
    imported = 0
    try:
        for episode in reader.episodes():
            index = int(episode.episode_index)
            length = int(episode.length)
            selected_episode = selected is None or index in selected
            if selected_episode and max_episodes is not None and imported >= max_episodes:
                selected_episode = False
            if not selected_episode:
                cursor_ns += round(length / reader.fps * 1e9) + round(1e9 / reader.fps)
                continue
            task = task_override or _task_text(episode.tasks[0] if episode.tasks else "")
            writer.begin_episode(
                f"ep_{index:04d}",
                task,
                outcome="unknown",
                start_ns=cursor_ns,
            )
            frames = episode.frames[drop_startup_frames:]
            if len(frames) < 2:
                raise DatasetError(
                    f"episode {index}: {len(frames)} frames left after dropping "
                    f"{drop_startup_frames} startup frames; need at least 2"
                )
            first_timestamp = frames[0].timestamp
            row = video_rows.get(index)
            if include_images and row is None:
                raise DatasetError(f"episode {index}: no meta/episodes row")
            previous_hashes: dict[str, str] = {}
            kept = 0
            for frame in frames:
                state = [float(frame.state[i]) for i in state_order]
                action = [float(frame.action[i]) for i in action_order]
                _check_envelope(state, profile, f"episode {index} state")
                _check_envelope(action, profile, f"episode {index} action")
                if dedup_images and include_images:
                    t_ns = cursor_ns + round(kept / reader.fps * 1e9)
                else:
                    t_ns = cursor_ns + round((frame.timestamp - first_timestamp) * 1e9)
                images: dict[str, tuple[np.ndarray, int]] = {}
                if include_images and row is not None:
                    for camera in profile.cameras:
                        feature = f"{_CAMERA_PREFIX}{camera.key}"
                        chunk = int(row[f"videos/{feature}/chunk_index"])
                        file_index = int(row[f"videos/{feature}/file_index"])
                        start_s = float(row[f"videos/{feature}/from_timestamp"])
                        key = (feature, chunk, file_index)
                        decoder = video_readers.get(key)
                        if decoder is None:
                            path = _video_path(source, feature, chunk, file_index)
                            if not path.is_file():
                                raise DatasetError(f"missing video {path}")
                            decoder = _VideoFrameReader(path)
                            video_readers[key] = decoder
                        images[camera.key] = (decoder.frame_at(start_s + frame.timestamp), t_ns)
                if dedup_images and images:
                    hashes = {
                        camera: hashlib.sha256(pixels.tobytes()).hexdigest()
                        for camera, (pixels, _) in images.items()
                    }
                    if any(previous_hashes.get(camera) == digest for camera, digest in hashes.items()):
                        continue
                    previous_hashes.update(hashes)
                writer.add_frame(t_ns=t_ns, state=state, action=action, images=images, truth=TRUTH)
                kept += 1
            writer.end_episode()
            imported += 1
            cursor_ns += round(length / reader.fps * 1e9) + round(1e9 / reader.fps)
    finally:
        for decoder in video_readers.values():
            decoder.close()

    root_hash = writer.finalize()
    return writer.root, root_hash
