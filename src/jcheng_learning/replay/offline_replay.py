"""OCU Closure L3 — offline historical replay (read-only).

Modes are kept strictly separate:

* ``OBSERVATION`` — re-emit the recorded measured state and observations in
  their original time order. No command is published.
* ``RECORDED_COMMAND`` — extract the recorded absolute joint-position actions
  after checking their semantics (length, units, joint order, finiteness). It
  returns data; it never dispatches to a plant or a device.
* ``COUNTERFACTUAL`` — not implemented here. It belongs to a simulation
  experiment and must never be labelled as a historical result.

Nothing in this module has a motion-authority path: there is no publisher, no
lease and no hardware import. Historical actions carry no current authorization.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from ..errors import DatasetError
from ..io.jsonl import read_jsonl
from ..native.reader import Episode, NativeDatasetReader
from ..provenance import has_state_derived_import


class ReplayMode(str, Enum):
    OBSERVATION = "OBSERVATION"
    RECORDED_COMMAND = "RECORDED_COMMAND"
    COUNTERFACTUAL = "COUNTERFACTUAL"


@dataclass(frozen=True)
class ReplaySample:
    frame_index: int
    t_ns: int
    state: tuple[float, ...]
    action: tuple[float, ...]
    truth: str
    valid: bool


@dataclass(frozen=True)
class ReplayReport:
    mode: str
    dataset_id: str
    dataset_root_hash: str
    source_class: str
    episode_id: str
    frame_count: int
    valid_frames: int
    joint_names: tuple[str, ...]
    duration_ns: int
    nominal_fps: float
    mean_dt_ns: float
    max_dt_ns: int
    monotonic: bool
    state_measurement_max_abs_diff: float | None
    action_alignment_max_abs_diff: float
    digest: str
    truth_labels: tuple[str, ...]
    motion_authority: str = "none"
    hardware_access: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "dataset_id": self.dataset_id,
            "dataset_root_hash": self.dataset_root_hash,
            "source_class": self.source_class,
            "episode_id": self.episode_id,
            "frame_count": self.frame_count,
            "valid_frames": self.valid_frames,
            "joint_names": list(self.joint_names),
            "duration_ns": self.duration_ns,
            "nominal_fps": self.nominal_fps,
            "mean_dt_ns": self.mean_dt_ns,
            "max_dt_ns": self.max_dt_ns,
            "monotonic": self.monotonic,
            "state_measurement_max_abs_diff": self.state_measurement_max_abs_diff,
            "action_alignment_max_abs_diff": self.action_alignment_max_abs_diff,
            "digest": self.digest,
            "truth_labels": list(self.truth_labels),
            "motion_authority": self.motion_authority,
            "hardware_access": self.hardware_access,
            "replay_is_live_robot_experiment": False,
        }


def _digest(samples: list[ReplaySample]) -> str:
    hasher = hashlib.sha256()
    for sample in samples:
        payload = {
            "i": sample.frame_index,
            "t": sample.t_ns,
            "s": [round(value, 12) for value in sample.state],
            "a": [round(value, 12) for value in sample.action],
            "v": sample.valid,
        }
        hasher.update(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        )
        hasher.update(b"\n")
    return "sha256:" + hasher.hexdigest()


def _find_episode(reader: NativeDatasetReader, episode_id: str) -> Episode:
    for episode in reader.episodes():
        if episode.episode_id == episode_id:
            return episode
    raise DatasetError(f"episode {episode_id!r} not found in {reader.dataset_id}")


def _finite(values: Any, label: str) -> tuple[float, ...]:
    if not isinstance(values, list) or not values:
        raise DatasetError(f"{label} must be a non-empty list")
    out = tuple(float(value) for value in values)
    if any(not math.isfinite(value) for value in out):
        raise DatasetError(f"{label} contains a non-finite value")
    return out


def _measurements(episode: Episode) -> dict[int, tuple[float, ...]]:
    path = episode.directory / "measurements.jsonl"
    if not path.is_file():
        return {}
    table: dict[int, tuple[float, ...]] = {}
    for _, record in read_jsonl(path):
        stamp = record.get("t_ns")
        positions = record.get("positions_rad")
        if stamp is None or positions is None:
            continue
        table[int(stamp)] = _finite(positions, f"{episode.episode_id} measurement")
    return table


def replay_observation(
    root: str | Path,
    episode_id: str | None = None,
    *,
    verify: bool = True,
    _reader: NativeDatasetReader | None = None,
) -> ReplayReport:
    """Re-emit one real episode's recorded observation stream (read-only)."""

    reader = _reader or NativeDatasetReader(Path(root), verify=verify)
    manifest = reader.manifest
    names = tuple(str(name) for name in manifest["state"]["names"])
    units = tuple(str(unit) for unit in manifest["state"].get("units", []))
    if len(units) != len(names):
        raise DatasetError("state.units length does not match state.names")
    truth = str(manifest["state"].get("truth", ""))
    if truth != "measured":
        raise DatasetError(f"state.truth is {truth!r}, expected 'measured'")

    episode = (
        _find_episode(reader, episode_id)
        if episode_id is not None
        else next(reader.episodes())
    )
    measurements = {} if has_state_derived_import(reader.provenance) else _measurements(episode)

    samples: list[ReplaySample] = []
    previous_t: int | None = None
    monotonic = True
    times: list[int] = []
    state_vs_measurement = None
    action_skew = 0.0
    valid = 0
    truth_labels: set[str] = set()

    for frame_index, frame in enumerate(episode.frames):
        t_ns = int(frame["t_ns"])
        if previous_t is not None and t_ns <= previous_t:
            monotonic = False
        previous_t = t_ns
        times.append(t_ns)

        observation = frame["observation"]
        state = _finite(observation.get("state"), f"frame {frame_index} state")
        if len(state) != len(names):
            raise DatasetError(
                f"frame {frame_index}: state has {len(state)} values, "
                f"expected {len(names)}"
            )
        action = _finite(frame.get("action", {}).get("values"), f"frame {frame_index} action")
        if len(action) != len(names):
            raise DatasetError(
                f"frame {frame_index}: action has {len(action)} values, "
                f"expected {len(names)}"
            )
        frame_truth = str(observation.get("truth", ""))
        truth_labels.add(frame_truth)
        is_valid = bool(frame.get("valid", False))
        valid += int(is_valid)

        recorded = measurements.get(t_ns)
        if recorded is not None and len(recorded) == len(state):
            state_vs_measurement = max(
                state_vs_measurement or 0.0,
                max(abs(a - b) for a, b in zip(state, recorded)),
            )

        samples.append(
            ReplaySample(
                frame_index=frame_index,
                t_ns=t_ns,
                state=state,
                action=action,
                truth=frame_truth,
                valid=is_valid,
            )
        )

    if not samples:
        raise DatasetError(f"episode {episode.episode_id} has no frames")
    if not monotonic:
        raise DatasetError(f"episode {episode.episode_id} timestamps are not strictly increasing")

    deltas = [b - a for a, b in zip(times, times[1:])]
    mean_dt = float(sum(deltas)) / len(deltas) if deltas else 0.0
    duration = times[-1] - times[0]

    # Action alignment: how far the recorded action is from the same-frame
    # measured state (a bounded, descriptive metric, not a success criterion).
    for sample in samples:
        action_skew = max(
            action_skew,
            max(abs(a - b) for a, b in zip(sample.action, sample.state)),
        )

    return ReplayReport(
        mode=ReplayMode.OBSERVATION.value,
        dataset_id=reader.dataset_id,
        dataset_root_hash=reader.root_hash,
        source_class=str(manifest.get("source_class", "")),
        episode_id=episode.episode_id,
        frame_count=len(samples),
        valid_frames=valid,
        joint_names=names,
        duration_ns=duration,
        nominal_fps=float(manifest.get("timing", {}).get("nominal_fps", 0.0)),
        mean_dt_ns=mean_dt,
        max_dt_ns=max(deltas) if deltas else 0,
        monotonic=monotonic,
        state_measurement_max_abs_diff=state_vs_measurement,
        action_alignment_max_abs_diff=action_skew,
        digest=_digest(samples),
        truth_labels=tuple(sorted(truth_labels)),
    )


def replay_all(root: str | Path, *, verify: bool = True) -> list[ReplayReport]:
    """Replay every episode of a dataset with one integrity verification.

    The dataset SHA256SUMS are checked once; each episode then reuses the same
    reader, which keeps a full-dataset batch practical.
    """

    reader = NativeDatasetReader(Path(root), verify=verify)
    reports: list[ReplayReport] = []
    for episode in reader.episodes():
        reports.append(
            replay_observation(
                root, episode.episode_id, verify=verify, _reader=reader
            )
        )
    return reports


def load_recorded_commands(root: str | Path, episode_id: str | None = None) -> list[ReplaySample]:
    """Return the recorded action stream after semantic checks; never dispatch."""

    report = replay_observation(root, episode_id)
    reader = NativeDatasetReader(Path(root), verify=True)
    manifest = reader.manifest
    action_meta = manifest.get("action", {})
    if str(action_meta.get("kind")) != "joint_position_absolute":
        raise DatasetError(
            f"unsupported action kind {action_meta.get('kind')!r}; only "
            "joint_position_absolute may be treated as recorded commands"
        )
    if tuple(action_meta.get("names", ())) != tuple(manifest["state"]["names"]):
        raise DatasetError("action.names does not match state.names")
    if str(action_meta.get("units", [""])[0]) != "rad":
        raise DatasetError("only radian joint actions are supported")
    episode = _find_episode(reader, episode_id or report.episode_id)
    return [
        ReplaySample(
            frame_index=index,
            t_ns=int(frame["t_ns"]),
            state=_finite(frame["observation"].get("state"), "state"),
            action=_finite(frame.get("action", {}).get("values"), "action"),
            truth=str(frame["observation"].get("truth", "")),
            valid=bool(frame.get("valid", False)),
        )
        for index, frame in enumerate(episode.frames)
    ]
