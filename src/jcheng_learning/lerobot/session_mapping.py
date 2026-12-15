"""Bind one native PiPER calibration to the actual input sessions.

A digest identifies a reviewed artifact. It cannot attest the physical setup.
Version 1 deliberately rejects mixed mappings and unsupported transforms.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..errors import DatasetError

JOINT_NAMES = tuple(f"joint{i}" for i in range(1, 7))
MAPPING_FILE = "session_mapping.json"
SCHEMA = "jcheng.piper.session-mapping.v1"


def _require(condition: bool, reason: str) -> None:
    if not condition:
        raise DatasetError(f"session mapping: {reason}")


def _unique(pairs):
    obj = {}
    for key, value in pairs:
        _require(key not in obj, f"duplicate key {key}")
        obj[key] = value
    return obj


def _digest(value: Any) -> bool:
    return isinstance(value, str) and bool(re.fullmatch("sha256:[0-9a-f]{64}", value))


def _number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _check_axes(axes: dict) -> None:
    _require(set(axes) == {"order", "units", "deg", "gripper_m", "sign", "offset_rad"}, "axis fields")
    _require(axes["order"] == [*JOINT_NAMES, "gripper"], "axis order")
    _require(axes["units"] == ["rad"] * 6 + ["m"], "SI units")
    for key, expected in (("sign", 1), ("offset_rad", 0)):
        values = axes[key]
        _require(isinstance(values, list) and len(values) == 6 and
                 all(_number(v) and v == expected for v in values), f"unsupported {key}")
    limits = axes["deg"]
    _require(isinstance(limits, list) and len(limits) == 6, "six degree ranges required")
    for pair in limits:
        _require(isinstance(pair, list) and len(pair) == 2 and all(map(_number, pair))
                 and pair[0] < pair[1] and math.isfinite(pair[1] - pair[0]), "degree range")
    jaw = axes["gripper_m"]
    _require(isinstance(jaw, list) and len(jaw) == 2 and all(map(_number, jaw))
             and jaw[0] == 0 < jaw[1] <= 0.1, "gripper range outside piper_x profile")


def _sources(history: list[dict], source: str, digest: str, count: int) -> tuple[dict, list]:
    inputs = [h["input"]["sessions"] for h in history if "sessions" in h["input"]]
    maps = [h["params"]["episode_mapping"] for h in history if "episode_mapping" in h["params"]]
    if not inputs and not maps:
        return {source: digest}, [source] * count
    _require(len(inputs) == len(maps) == 1, "ambiguous or incomplete session history")
    sessions = {s["dataset_id"]: s["files_sha256"] for s in inputs[0]}
    _require(len(sessions) == len(inputs[0]), "duplicate input session")
    owners: list[str | None] = [None] * count
    for row in maps[0]:
        name, index = row["session"], row["clean_episode"]
        _require(name in sessions, "unknown history session")
        if index is None:
            _require(row.get("operation") == "excluded", "unexplained excluded episode")
            continue
        _require(type(index) is int and 0 <= index < count and owners[index] is None,
                 "invalid or duplicate clean episode")
        owners[index] = name
    _require(None not in owners, "missing clean episode")
    return sessions, owners


@dataclass(frozen=True)
class SessionMapping:
    raw: bytes
    digest: str
    ranges: dict[str, tuple[float, float]]
    stroke: float

    @property
    def params(self) -> dict:
        return {"calibration": MAPPING_FILE, "session_mapping_sha256": self.digest,
                "gripper_stroke_m": self.stroke, "action_semantics": "requested",
                "physical_calibration": "unverified"}


def load_mapping(path: Path | None, pin: str | None, *, profile: str, operator: str,
                 source: str, digest: str, history: list[dict], count: int) -> SessionMapping:
    _require(path is not None and _digest(pin), "require --session-mapping and --mapping-sha256")
    _require(profile == "piper_x", "unsupported profile")
    try:
        _require(not path.is_symlink() and path.is_file(), "regular mapping file required")
        raw = path.read_bytes()
        actual = "sha256:" + hashlib.sha256(raw).hexdigest()
        _require(actual == pin, "digest mismatch")
        doc = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
        _require(set(doc) == {"schema", "profile", "operator_session_id", "source",
                             "sessions", "episode_sessions", "import_mapping"}, "document fields")
        _require(doc["schema"] == SCHEMA and doc["profile"] == profile
                 and doc["operator_session_id"] == operator, "schema, profile or operator session")
        _require(_digest(digest) and doc["source"] == {"dataset_id": source, "files_sha256": digest},
                 "source identity or digest mismatch")
        inputs, owners = _sources(history, source, digest, count)
        _require(count > 0 and owners == doc["episode_sessions"], "episode/session mismatch")
        axes = doc["import_mapping"]
        _check_axes(axes)
        seen = set()
        for item in doc["sessions"]:
            _require(set(item) == {"dataset_id", "files_sha256", "basis", "evidence_sha256",
                                   "leader", "follower"}, "session fields")
            name = item["dataset_id"]
            _require(isinstance(name, str) and name.strip() and name not in seen
                     and _digest(item["files_sha256"]) and inputs.get(name) == item["files_sha256"],
                     "unbound or duplicate recording session")
            seen.add(name)
            _require(item["basis"] in ("runtime_snapshot", "offline_reconstruction")
                     and _digest(item["evidence_sha256"]), "missing evidence or unsupported basis")
            for role in ("leader", "follower"):
                _check_axes(item[role])
                _require(item[role] == axes, f"{name} {role} differs from import mapping")
        _require(seen == set(inputs), "missing recording session")
        return SessionMapping(raw, actual, dict(zip(JOINT_NAMES, map(tuple, axes["deg"]), strict=True)),
                              axes["gripper_m"][1])
    except (OSError, TypeError, ValueError, KeyError, OverflowError, RecursionError) as exc:
        raise DatasetError(f"invalid session mapping: {exc}") from exc
