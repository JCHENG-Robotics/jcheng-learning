"""Cross-check imported row sidecars against native data, without opening upstream paths."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from ..errors import DatasetError
from ..io.jsonl import read_jsonl
from ..io.paths import resolve_member, validate_member_ref


def _index(value: Any) -> int:
    if type(value) is not int or value < 0:
        raise DatasetError("expected a non-negative integer")
    return value


def _seconds(value: Any) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise DatasetError("invalid source time")
    return value


def check_mapping(
    directory: Path,
    frames: list[dict[str, Any]],
    manifest: dict[str, Any],
    params: dict[str, Any],
    *,
    derived: bool,
) -> list[dict[str, bool]]:
    """Return expected per-camera repeats so the decoder can verify them in one pass."""
    rows = [row for _, row in read_jsonl(resolve_member(directory, "source_frames.jsonl"))]
    if not rows or len(rows) != len(frames):
        raise DatasetError("incomplete source frame mapping")
    if manifest["timing"]["clock_source"] != "lerobot" or params.get("row_policy") != "preserve":
        raise DatasetError("invalid mapped source clock or row policy")
    start = _seconds(rows[0]["source_timestamp_s"])
    offset = _index(rows[0]["source_index"])
    first = _index(params.get("drop_startup_frames", 0))
    fps = manifest["timing"]["nominal_fps"]
    if derived:
        offset = 0
        for entry in manifest["episodes"]:
            if entry["id"] == directory.name:
                break
            offset += entry["frames"]
        first = 0
        measurements = [
            row for _, row in read_jsonl(resolve_member(directory, "measurements.jsonl"))
        ]
        if len(measurements) != len(rows):
            raise DatasetError("incomplete derived measurements")
    repeats = []
    for i, (row, frame) in enumerate(zip(rows, frames, strict=True)):
        stamp = _seconds(row["source_timestamp_s"])
        episode = _index(row["source_episode_index"])
        if (f"ep_{episode:04d}" != directory.name or _index(row["frame_index"]) != i
                or _index(row["source_frame_index"]) != i + first
                or _index(row["source_index"]) != i + offset):
            raise DatasetError(f"source index mismatch at frame {i}")
        if (row["physical_capture_ns"] is not None or _index(row["t_ns"]) != frame["t_ns"]
                or row["t_ns"] != frames[0]["t_ns"] + round((stamp - start) * 1e9)):
            raise DatasetError(f"source time mismatch at frame {i}")
        obs = frame["observation"]
        if derived:
            record = measurements[i]
            if (obs["truth"] != "unknown" or record["source"] != "lerobot.observation.state"
                    or record["independent"] is not False or record["units"] != manifest["state"]["units"]
                    or record["values"] != obs["state"] or _index(record["source_index"]) != offset + i
                    or _index(record["t_ns"]) != frame["t_ns"]):
                raise DatasetError(f"invalid derived measurement at frame {i}")
        if not isinstance(row["cameras"], dict) or set(row["cameras"]) != set(obs["images"]):
            raise DatasetError(f"camera mapping mismatch at frame {i}")
        flags = {}
        for name, camera in row["cameras"].items():
            path = validate_member_ref(camera["path"])
            num, den = camera["time_base"]
            target = _seconds(camera["target_s"])
            if (not path.startswith(f"videos/observation.images.{name}/")
                    or type(camera["pts"]) is not int or not _index(num) or not _index(den)
                    or abs(camera["pts"] * num / den - target) >= 0.5 / fps
                    or abs(target - rows[0]["cameras"][name]["target_s"] - (stamp - start)) > 1e-8
                    or path != rows[0]["cameras"][name]["path"]
                    or type(camera["duplicate"]) is not bool
                    or obs["images"][name]["stamp_ns"] != row["t_ns"]):
                raise DatasetError(f"invalid video mapping at frame {i}")
            flags[name] = camera["duplicate"]
        repeats.append(flags)
    return repeats
