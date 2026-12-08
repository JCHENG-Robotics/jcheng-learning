"""Read-only PiPER X recorder semantics for LeRobot v3 datasets.

KIC-20261208-G1 needs to distinguish four different things that all look
like a ``jointN.pos`` column in a LeRobot file:

* raw PiPER follower values normalised to ``RANGE_M100_100``;
* raw values interpreted as degrees (the DTC-CRM hypothesis);
* raw values interpreted as radians (an explicit negative control);
* canonical SI joint states in radians and metres.

The first case is documented by the capture stack used for
``piper_20261129_085556_train`` and by the exact frame match to the canonical
``own-real-piper_x-20261129-000004`` dataset.  The other cases are retained as
diagnostic candidates only.  This module never writes to the source dataset.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pyarrow.parquet as pq

from ..io.hashing import file_sha256
from .v3_reader import LeRobotV3Reader

JOINT_NAMES = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")
FIELD_NAMES = JOINT_NAMES + ("gripper",)

#: ``lerobot_robot_piper.piper_follower MotorCalibration`` converted to degrees,
#: as recorded in ``own-real-piper_x-20261129-000004/provenance.json``.  These
#: are recorder calibration ranges, not URDF limits and not firmware limits.
CALIBRATION_DEG = {
    "joint1": (-150.0, 150.0),
    "joint2": (0.0, 180.0),
    "joint3": (-170.0, 0.0),
    "joint4": (-100.0, 100.0),
    "joint5": (-65.0, 65.0),
    "joint6": (-100.0, 130.0),
}

#: ``follower_speed.py GRIPPER_RANGE_MAX = 99500`` (0.0995 m), recorded in the
#: capture stack and in the own-real provenance block.
GRIPPER_STROKE_M = 0.0995

#: Pinned MIT URDF limits (``agx_arm_urdf@680fa925``), used only to report
#: model compatibility.  They are narrower than the recorder calibration on
#: J4/J5 and wider on J6; neither set is silently substituted for the other.
URDF_LIMITS_RAD = {
    "joint1": (-2.6179938, 2.6179938),
    "joint2": (0.0, 3.1415926),
    "joint3": (-2.9670597, 0.0),
    "joint4": (-1.553343, 1.553343),
    "joint5": (-1.553343, 1.553343),
    "joint6": (-2.9670597, 2.9670597),
}

#: Firmware command envelope used by the runtime profile (R38, piper_sdk
#: 0.6.2): j1 +/-150, j2 0..180, j3 -170..0, j4 +/-100, j5 +/-70,
#: j6 +/-120 degrees.  Deliberately independent of ``CALIBRATION_DEG``: the
#: recorder calibration is narrower on J4/J5 and wider on J6, so deriving one
#: from the other would misreport firmware violations in both directions.
FIRMWARE_LIMITS_RAD = {
    "joint1": (math.radians(-150.0), math.radians(150.0)),
    "joint2": (0.0, math.radians(180.0)),
    "joint3": (math.radians(-170.0), 0.0),
    "joint4": (math.radians(-100.0), math.radians(100.0)),
    "joint5": (math.radians(-70.0), math.radians(70.0)),
    "joint6": (math.radians(-120.0), math.radians(120.0)),
}


@dataclass(frozen=True)
class MappingProfile:
    """One explicit raw-to-canonical mapping.

    ``status`` describes the *mapping definition*, not the dataset it is
    applied to.  Dataset-level applicability is decided by the audit and is
    recorded in the resulting manifest.
    """

    mapping_id: str
    version: str
    description: str
    source_unit: str
    signs: tuple[int, ...]
    zero_offsets_rad: tuple[float, ...]
    status: str
    evidence: tuple[str, ...]
    calibration_deg: Mapping[str, tuple[float, float]] | None = None
    gripper_stroke_m: float | None = None
    gripper_mm_scale: float | None = None
    gripper_inverted: bool = False


PROFILES: dict[str, MappingProfile] = {
    "piper_m100_100_calibrated_v1": MappingProfile(
        mapping_id="piper_m100_100_calibrated_v1",
        version="1.0.0",
        description=(
            "Raw PiPER follower columns normalised to RANGE_M100_100, "
            "un-normalised through the recorder MotorCalibration, then "
            "converted to radians; gripper 0..100 maps to the measured "
            "0.0995 m stroke."
        ),
        source_unit="normalized_m100_100",
        signs=(1, 1, 1, 1, 1, 1),
        zero_offsets_rad=(0.0,) * 6,
        status="DOCUMENTED",
        evidence=(
            "jcheng-learning:src/jcheng_learning/lerobot/own_real.py "
            "DEFAULT_CALIBRATION_DEG",
            "own-real-piper_x-20261129-000004/provenance.json calibration",
            "piper_20261129_085556_train raw-to-canonical frame match",
        ),
        calibration_deg=CALIBRATION_DEG,
        gripper_stroke_m=GRIPPER_STROKE_M,
    ),
    "piper_m100_100_calibrated_inverted_gripper_v1": MappingProfile(
        mapping_id="piper_m100_100_calibrated_inverted_gripper_v1",
        version="1.0.0",
        description=(
            "Same arm mapping as piper_m100_100_calibrated_v1, but the "
            "gripper channel is inverted: raw 0.2 is fully open and high "
            "values close on the object.  This is the observed 1127-20 "
            "recording convention; it is dataset-specific, not global."
        ),
        source_unit="normalized_m100_100",
        signs=(1, 1, 1, 1, 1, 1),
        zero_offsets_rad=(0.0,) * 6,
        status="INFERRED",
        evidence=(
            "1127-20 action/state sequence: start/end ~0.2, grasp plateau 93-99",
            "DTC-CRM dataset episode identification, gripper channel inversion note",
            "own-real-piper_x-20261129-000004 starts/ends near 0 and opens positive",
        ),
        calibration_deg=CALIBRATION_DEG,
        gripper_stroke_m=GRIPPER_STROKE_M,
        gripper_inverted=True,
    ),
    "raw_degrees_hypothesis": MappingProfile(
        mapping_id="raw_degrees_hypothesis",
        version="1.0.0",
        description=(
            "DTC-CRM candidate: treat the raw arm columns as degrees and the "
            "gripper as millimetres.  Kept as a diagnostic/ablation group."
        ),
        source_unit="degree",
        signs=(1, 1, 1, 1, 1, 1),
        zero_offsets_rad=(0.0,) * 6,
        status="INFERRED_NEGATIVE_CONTROL",
        evidence=("DTC-CRM-20261208-G1 report, historical-data section",),
        gripper_mm_scale=0.001,
    ),
    "raw_radians_hypothesis": MappingProfile(
        mapping_id="raw_radians_hypothesis",
        version="1.0.0",
        description=(
            "DTC-CRM negative control: treat the raw columns directly as "
            "radians.  It is numerically impossible for this recorder."
        ),
        source_unit="radian",
        signs=(1, 1, 1, 1, 1, 1),
        zero_offsets_rad=(0.0,) * 6,
        status="INFERRED_NEGATIVE_CONTROL",
        evidence=("DTC-CRM-20261208-G1 report, historical-data section",),
        gripper_mm_scale=0.001,
    ),
}


def get_profile(mapping_id: str) -> MappingProfile:
    try:
        return PROFILES[mapping_id]
    except KeyError as exc:
        raise ValueError(
            f"unknown PiPER mapping {mapping_id!r}; choose from {sorted(PROFILES)}"
        ) from exc


def normalized_m100_to_deg(
    values: Sequence[float] | np.ndarray,
    calibration_deg: Mapping[str, tuple[float, float]] = CALIBRATION_DEG,
) -> np.ndarray:
    """Un-normalise ``-100..100`` arm values to the recorder's degree range."""

    array = np.asarray(values, dtype=np.float64)
    if array.shape[-1] != 6:
        raise ValueError(f"expected 6 arm values, got shape {array.shape}")
    lower = np.asarray([calibration_deg[name][0] for name in JOINT_NAMES])
    upper = np.asarray([calibration_deg[name][1] for name in JOINT_NAMES])
    if np.any((array < -100.5) | (array > 100.5)):
        raise ValueError("arm values fall outside the RANGE_M100_100 domain")
    return lower + (array + 100.0) / 200.0 * (upper - lower)


def normalized_m100_to_rad(
    values: Sequence[float] | np.ndarray,
    calibration_deg: Mapping[str, tuple[float, float]] = CALIBRATION_DEG,
) -> np.ndarray:
    return np.radians(normalized_m100_to_deg(values, calibration_deg))


def normalized_gripper_to_m(
    values: Sequence[float] | np.ndarray,
    stroke_m: float = GRIPPER_STROKE_M,
) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if np.any((array < -0.5) | (array > 100.5)):
        raise ValueError("gripper values fall outside the 0..100 domain")
    return np.clip(array, 0.0, 100.0) / 100.0 * stroke_m


def canonicalize(
    values: Sequence[float] | np.ndarray,
    mapping_id: str = "piper_m100_100_calibrated_v1",
) -> np.ndarray:
    """Map ``(..., 7)`` raw rows to canonical ``rad,rad,...,m`` values.

    The output shape is unchanged.  No clipping is applied to arm values: an
    out-of-range raw value is an error, not something to hide.  The gripper is
    clipped only at its documented closed (0) and fully open (stroke) ends,
    because the recorder's 0..100 domain itself has those physical ends.
    """

    array = np.asarray(values, dtype=np.float64)
    if array.shape[-1] != 7:
        raise ValueError(f"expected 7 values, got shape {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError("PiPER recorder values must be finite")
    profile = get_profile(mapping_id)
    arm = array[..., :6]
    grip = array[..., 6]
    if profile.source_unit == "normalized_m100_100":
        canonical_arm = normalized_m100_to_rad(arm, profile.calibration_deg or CALIBRATION_DEG)
        canonical_grip = normalized_gripper_to_m(
            grip, profile.gripper_stroke_m or GRIPPER_STROKE_M
        )
        if profile.gripper_inverted:
            canonical_grip = (profile.gripper_stroke_m or GRIPPER_STROKE_M) - canonical_grip
    elif profile.source_unit == "degree":
        canonical_arm = np.radians(arm)
        canonical_grip = np.clip(grip * (profile.gripper_mm_scale or 0.001), 0.0, 0.1)
    elif profile.source_unit == "radian":
        canonical_arm = np.array(arm, dtype=np.float64)
        canonical_grip = np.clip(grip * (profile.gripper_mm_scale or 0.001), 0.0, 0.1)
    else:  # pragma: no cover - guarded by the profile table
        raise ValueError(f"unsupported source unit {profile.source_unit!r}")
    signs = np.asarray(profile.signs, dtype=np.float64)
    offsets = np.asarray(profile.zero_offsets_rad, dtype=np.float64)
    canonical_arm = canonical_arm * signs + offsets
    return np.concatenate([canonical_arm, np.expand_dims(canonical_grip, -1)], axis=-1)


def limit_report(canonical: np.ndarray) -> dict[str, dict[str, object]]:
    """Count and quantify model/firmware limit violations per joint."""

    report: dict[str, dict[str, object]] = {}
    for index, name in enumerate(FIELD_NAMES):
        column = np.asarray(canonical)[..., index]
        finite = column[np.isfinite(column)]
        urdf_lower, urdf_upper = URDF_LIMITS_RAD.get(name, (0.0, 0.1))
        fw_lower, fw_upper = FIRMWARE_LIMITS_RAD.get(name, (0.0, 0.1))
        if name == "gripper":
            urdf_lower, urdf_upper = 0.0, 0.1
            fw_lower, fw_upper = 0.0, GRIPPER_STROKE_M
        report[name] = {
            "min": float(finite.min()) if finite.size else None,
            "max": float(finite.max()) if finite.size else None,
            "urdf_lower": urdf_lower,
            "urdf_upper": urdf_upper,
            "firmware_lower": fw_lower,
            "firmware_upper": fw_upper,
            "urdf_violations": int(
                np.count_nonzero((finite < urdf_lower - 1e-9) | (finite > urdf_upper + 1e-9))
            ),
            "firmware_violations": int(
                np.count_nonzero((finite < fw_lower - 1e-9) | (finite > fw_upper + 1e-9))
            ),
            "max_urdf_excess": float(
                max(
                    np.max(finite - urdf_upper, initial=0.0),
                    np.max(urdf_lower - finite, initial=0.0),
                )
            )
            if finite.size
            else None,
        }
    return report


def _fingerprint(paths: Iterable[Path], root: Path) -> tuple[list[dict[str, str]], str]:
    files: list[dict[str, str]] = []
    digest = hashlib.sha256()
    for path in sorted(paths):
        relative = path.relative_to(root).as_posix()
        sha = file_sha256(path)
        files.append({"path": relative, "sha256": sha})
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(sha))
    return files, "sha256:" + digest.hexdigest()


def dataset_fingerprint(root: Path) -> dict[str, object]:
    """Fingerprint state/action data and metadata, excluding media bytes.

    Videos and images dominate the byte count and are not needed to identify
    the joint semantics.  The manifest states this boundary explicitly so a
    consumer cannot mistake it for a full-tree digest.
    """

    root = Path(root)
    candidates: list[Path] = []
    for pattern in (
        "data/**/*.parquet",
        "meta/**/*.json",
        "meta/**/*.parquet",
        "manifest.json",
    ):
        candidates.extend(root.glob(pattern))
    files, digest = _fingerprint(candidates, root)
    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    return {
        "algorithm": "sha256(sorted relative path + NUL + file sha256)",
        "scope": "data parquet, meta json/parquet and manifest.json; media excluded",
        "files": files,
        "fingerprint": digest,
        "total_frames": int(info.get("total_frames", 0)),
        "total_episodes": int(info.get("total_episodes", 0)),
        "fps": int(info.get("fps", 0)),
        "robot_type": info.get("robot_type"),
        "feature_names": {
            "state": list(info.get("features", {}).get("observation.state", {}).get("names", [])),
            "action": list(info.get("features", {}).get("action", {}).get("names", [])),
        },
    }


def _read_state_action(root: Path) -> tuple[np.ndarray, np.ndarray, list[dict[str, object]]]:
    reader = LeRobotV3Reader(root)
    if reader.state_names != tuple(f"{name}.pos" for name in FIELD_NAMES):
        raise ValueError(f"unexpected state names: {reader.state_names}")
    if reader.action_names != reader.state_names:
        raise ValueError("state and action names differ")
    states: list[tuple[float, ...]] = []
    actions: list[tuple[float, ...]] = []
    episodes: list[dict[str, object]] = []
    for episode in reader.episodes():
        if not episode.frames:
            raise ValueError(f"episode {episode.episode_index} is empty")
        for frame in episode.frames:
            states.append(frame.state)
            actions.append(frame.action)
        stamps = [frame.timestamp for frame in episode.frames]
        deltas = np.diff(np.asarray(stamps, dtype=np.float64))
        episodes.append(
            {
                "episode_index": episode.episode_index,
                "length": episode.length,
                "timestamp_start": float(stamps[0]),
                "timestamp_end": float(stamps[-1]),
                "median_dt_s": float(np.median(deltas)) if deltas.size else None,
                "max_dt_s": float(deltas.max()) if deltas.size else None,
                "non_monotonic": bool(deltas.size and np.any(deltas < 0)),
                "duplicate_timestamps": int(np.count_nonzero(deltas == 0)),
            }
        )
    return (
        np.asarray(states, dtype=np.float64),
        np.asarray(actions, dtype=np.float64),
        episodes,
    )


def _raw_delta(state: np.ndarray, action: np.ndarray) -> dict[str, dict[str, float]]:
    delta = action - state
    return {
        name: {
            "mean": float(np.mean(delta[:, index])),
            "median": float(np.median(delta[:, index])),
            "p01": float(np.percentile(delta[:, index], 1)),
            "p99": float(np.percentile(delta[:, index], 99)),
            "abs_max": float(np.max(np.abs(delta[:, index]))),
        }
        for index, name in enumerate(FIELD_NAMES)
    }


def audit_dataset(
    root: Path,
    *,
    mapping_ids: Sequence[str] = (
        "piper_m100_100_calibrated_v1",
        "raw_degrees_hypothesis",
        "raw_radians_hypothesis",
    ),
    applicability: str = "UNKNOWN",
    recorder_evidence: Sequence[str] = (),
) -> dict[str, object]:
    """Audit one LeRobot v3 dataset without modifying it.

    ``applicability`` is the dataset-level status for the preferred mapping.
    It is deliberately separate from the mapping profile's own evidence: a
    verified recorder mapping applied to an unverified dataset remains
    dataset-level INFERRED.
    """

    root = Path(root)
    states, actions, episodes = _read_state_action(root)
    fingerprint = dataset_fingerprint(root)
    raw_ranges = {
        name: {
            "min": float(states[:, index].min()),
            "max": float(states[:, index].max()),
            "action_min": float(actions[:, index].min()),
            "action_max": float(actions[:, index].max()),
        }
        for index, name in enumerate(FIELD_NAMES)
    }
    candidates: dict[str, dict[str, object]] = {}
    for mapping_id in mapping_ids:
        profile = get_profile(mapping_id)
        try:
            canonical_state = canonicalize(states, mapping_id)
            canonical_action = canonicalize(actions, mapping_id)
        except ValueError as exc:
            candidates[mapping_id] = {
                "status": "REJECTED_DOMAIN",
                "error": str(exc),
                "mapping": {
                    "version": profile.version,
                    "source_unit": profile.source_unit,
                    "signs": list(profile.signs),
                    "zero_offsets_rad": list(profile.zero_offsets_rad),
                    "status": profile.status,
                },
            }
            continue
        candidates[mapping_id] = {
            "status": "EVALUATED",
            "mapping": {
                "version": profile.version,
                "source_unit": profile.source_unit,
                "signs": list(profile.signs),
                "zero_offsets_rad": list(profile.zero_offsets_rad),
                "status": profile.status,
                "gripper_stroke_m": profile.gripper_stroke_m,
                "gripper_inverted": profile.gripper_inverted,
                "calibration_deg": profile.calibration_deg,
            },
            "state_limits": limit_report(canonical_state),
            "action_limits": limit_report(canonical_action),
            "action_minus_state": _raw_delta(canonical_state, canonical_action),
        }
    return {
        "schema": "jcheng.kic.piper_dataset_audit.v1",
        "dataset_root": str(root),
        "dataset_fingerprint": fingerprint,
        "raw_ranges": raw_ranges,
        "episodes": episodes,
        "mapping_applicability": applicability,
        "mapping_candidates": candidates,
        "recorder_evidence": list(recorder_evidence),
        "read_only": True,
    }
