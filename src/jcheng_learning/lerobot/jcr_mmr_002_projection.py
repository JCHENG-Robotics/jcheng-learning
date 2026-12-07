"""Project a sealed JCR-MMR-002 Episode into ecosystem-order frames (pure).

A sealed JCR-MMR-002 Episode is a ``manifest.json`` plus ``events.jsonl``. This module
performs the read-only projection that a dataset writer can consume:

- sort ``robot_state`` events by timestamp;
- hold the last admitted ``command`` (``accepted_domain_mask & 12``) and apply
  the separate ``teleop_hand_input`` gripper lane;
- convert state/action to the ecosystem ``L7, LG, R7, RG`` order;
- attach the nearest media-reference metadata per camera (no bytes).

It does not read media bytes, write a dataset, or consume the live event
stream. B3 ``datasets/jcr-mmr-002/mapping.py`` is the reference.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..jcr_mmr_002_order import B3_ACTION_FIELDS, ECOSYSTEM_ACTION_FIELDS, b3_to_ecosystem
from .jcr_mmr_002_events import action_values, state_values


@dataclass(frozen=True)
class SealedEpisode:
    path: Path
    manifest: dict[str, Any]
    events: list[dict[str, Any]]


@dataclass(frozen=True)
class ProjectedEpisode:
    frames: list[dict[str, Any]]
    sidecar: dict[str, Any]


def load_sealed_episode(path: str | Path) -> SealedEpisode:
    """Read ``manifest.json`` + ``events.jsonl`` from a sealed episode directory."""
    root = Path(path)
    manifest_path = root / "manifest.json"
    events_path = root / "events.jsonl"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"cannot read JCR-MMR-002 manifest: {manifest_path}") from exc
    if not isinstance(manifest, dict):
        raise ValueError(f"{manifest_path} must contain a JSON object")
    events: list[dict[str, Any]] = []
    try:
        for line in events_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            event = json.loads(line)
            if not isinstance(event, dict):
                raise ValueError(f"{events_path}: event must be a JSON object")
            events.append(event)
    except OSError as exc:
        raise ValueError(f"cannot read JCR-MMR-002 events: {events_path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"{events_path} is not valid JSON lines") from exc
    return SealedEpisode(root, manifest, events)


def _nearest_media(
    media: list[dict[str, Any]], sensor_id: str, target_ns: int
) -> dict[str, Any] | None:
    candidates = [item for item in media if item.get("sensor_id") == sensor_id]
    if not candidates:
        return None
    best = min(
        candidates,
        key=lambda item: abs(int(item.get("capture_timestamp_ns", 0)) - target_ns),
    )
    capture_ns = int(best.get("capture_timestamp_ns", 0))
    return {
        "sensor_id": sensor_id,
        "sequence_id": int(best.get("sequence_id", 0)),
        "frame_id": best.get("frame_id", ""),
        "producer_backend": best.get("producer_backend", ""),
        "capture_timestamp_ns": capture_ns,
        "receipt_timestamp_ns": int(best.get("receipt_timestamp_ns", 0)),
        "signed_skew_ns": capture_ns - target_ns,
        "uri": best.get("uri", ""),
        "encoding": best.get("encoding", ""),
        "kind": best.get("kind", ""),
        "width": int(best.get("width", 0)),
        "height": int(best.get("height", 0)),
        "sha256": best.get("sha256", ""),
        "content_size_bytes": int(best.get("content_size_bytes", 0)),
        "timestamp_quality": best.get("timestamp_quality", ""),
        "timestamp_uncertainty_ns": int(best.get("timestamp_uncertainty_ns", 0)),
    }


def _task_text(manifest: dict[str, Any]) -> str:
    task = manifest.get("task") or {}
    if not isinstance(task, dict):
        return ""
    return str(task.get("instruction") or task.get("name") or task.get("code") or "")


def _command_mask(command: dict[str, Any]) -> int:
    return int(command.get("accepted_domain_mask", 0))


def project_episode(
    episode: SealedEpisode,
    *,
    cameras: tuple[str, ...] | list[str] = (),
) -> ProjectedEpisode:
    """Project a sealed episode into ecosystem-order frames + sidecar.

    Raises when there is no ``robot_state`` event. Commands are admitted only
    when ``accepted_domain_mask & 12``; missing/invalid command arms fall back
    to the previous action (hold).
    """
    states = sorted(
        (event for event in episode.events if event.get("type") == "robot_state"),
        key=lambda event: int(event.get("timestamp_ns", 0)),
    )
    if not states:
        raise ValueError("JCR-MMR-002 episode has no robot_state events")
    commands = sorted(
        (event for event in episode.events if event.get("type") == "command"),
        key=lambda event: int(event.get("dispatch_timestamp_ns", 0)),
    )
    media = [event for event in episode.events if event.get("type") == "media_reference"]
    hand_inputs = sorted(
        (event for event in episode.events if event.get("type") == "teleop_hand_input"),
        key=lambda event: int(event.get("timestamp_ns", 0)),
    )
    lifecycle_by_sequence: dict[int, list[dict[str, Any]]] = {}
    for event in episode.events:
        if event.get("type") != "command_lifecycle_transition":
            continue
        lifecycle_by_sequence.setdefault(int(event.get("sequence_id", 0)), []).append(event)

    start_ns = int(
        episode.manifest.get("started_timestamp_ns") or states[0].get("timestamp_ns", 0)
    )
    task = _task_text(episode.manifest)
    frames: list[dict[str, Any]] = []
    previous_values: dict[str, float] = {name: 0.0 for name in B3_ACTION_FIELDS}
    previous_sequence = 0
    previous_dispatch_ns = 0

    for index, state_event in enumerate(states):
        state_ns = int(state_event.get("timestamp_ns", 0))
        state = state_values(state_event)

        selected_command = None
        for command in commands:
            if int(command.get("dispatch_timestamp_ns", 0)) > state_ns:
                break
            if _command_mask(command) & 12:
                selected_command = command
        action_source = "hold"
        if selected_command is not None:
            try:
                command_values = action_values(selected_command, fallback=previous_values)
            except ValueError:
                selected_command = None
            else:
                previous_values = command_values
                previous_sequence = int(
                    (selected_command.get("command") or {}).get("sequence_id", 0)
                )
                previous_dispatch_ns = int(
                    selected_command.get("dispatch_timestamp_ns", 0)
                )
                action_source = "command"

        latest_hand = None
        for hand in hand_inputs:
            if int(hand.get("timestamp_ns", 0)) > state_ns:
                break
            latest_hand = hand
        gripper_action_source = "command" if selected_command is not None else "hold"
        if latest_hand is not None:
            updated = False
            if latest_hand.get("left_target_valid"):
                previous_values["left_gripper.pos"] = float(
                    latest_hand.get("left_opening", 0.0)
                )
                updated = True
            if latest_hand.get("right_target_valid"):
                previous_values["right_gripper.pos"] = float(
                    latest_hand.get("right_opening", 0.0)
                )
                updated = True
            if updated:
                gripper_action_source = "teleop_hand_input"
                if action_source != "command":
                    action_source = "teleop_hand_input"

        if index == 0 and action_source == "hold":
            action_source = "none"
        action_b3 = [previous_values[name] for name in B3_ACTION_FIELDS]
        media_refs = {}
        for role in cameras:
            ref = _nearest_media(media, role, state_ns)
            if ref is not None:
                media_refs[role] = ref
        frames.append(
            {
                "frame_index": index,
                "timestamp_ns": state_ns,
                "timestamp": (state_ns - start_ns) / 1_000_000_000.0,
                "task": task,
                "state": b3_to_ecosystem([state[name] for name in B3_ACTION_FIELDS]),
                "action": b3_to_ecosystem(action_b3),
                "state_sample_lateness_ns": int(
                    state_event.get("sample_lateness_ns", 0)
                ),
                "action_source": action_source,
                "gripper_action_source": gripper_action_source,
                "action_sequence_id": previous_sequence,
                "action_dispatch_timestamp_ns": previous_dispatch_ns,
                "media": media_refs,
            }
        )

    command_sidecars = []
    for command in commands:
        sequence_id = int((command.get("command") or {}).get("sequence_id", 0))
        try:
            raw_action = b3_to_ecosystem(
                [action_values(command)[name] for name in B3_ACTION_FIELDS]
            )
        except ValueError:
            raw_action = None
        command_sidecars.append(
            {
                "sequence_id": sequence_id,
                "dispatch_timestamp_ns": int(command.get("dispatch_timestamp_ns", 0)),
                "source_timestamp_ns": int(
                    (command.get("command") or {}).get("source_timestamp_ns", 0)
                ),
                "dispatch_status": command.get("dispatch_status", ""),
                "dispatch_failure_status": command.get("dispatch_failure_status", ""),
                "dispatch_detail": command.get("dispatch_detail", ""),
                "accepted_domain_mask": _command_mask(command),
                "failed_domain_mask": int(command.get("failed_domain_mask", 0)),
                "raw_action": raw_action,
                "lifecycle": [
                    {
                        "timestamp_ns": int(item.get("timestamp_ns", 0)),
                        "previous_state": item.get("previous_state", ""),
                        "new_state": item.get("new_state", ""),
                        "status": item.get("status", ""),
                        "detail": item.get("detail", ""),
                    }
                    for item in sorted(
                        lifecycle_by_sequence.get(sequence_id, []),
                        key=lambda item: int(item.get("timestamp_ns", 0)),
                    )
                ],
            }
        )

    sidecar = {
        "schema": "jcheng.jcr-mmr-002.sealed_projection.v1",
        "episode": {
            "episode_id": episode.manifest.get("episode_id", ""),
            "task_id": episode.manifest.get("task_id", ""),
            "scene_id": episode.manifest.get("scene_id", ""),
            "state": episode.manifest.get("state", ""),
            "success": bool(episode.manifest.get("success", False)),
            "qualified": bool(episode.manifest.get("qualified", False)),
            "outcome": episode.manifest.get("outcome", ""),
            "contract_versions": episode.manifest.get("contract_versions", {}),
            "integrity": episode.manifest.get("integrity", {}),
            "collection_contract": episode.manifest.get("collection_contract", {}),
        },
        "state_order": list(ECOSYSTEM_ACTION_FIELDS),
        "action_order": list(ECOSYSTEM_ACTION_FIELDS),
        "time_anchor_ns": start_ns,
        "time_anchor": "JCR-MMR-002 monotonic episode start",
        "commands": command_sidecars,
        "frames": [
            {
                "frame_index": frame["frame_index"],
                "timestamp_ns": frame["timestamp_ns"],
                "state_sample_lateness_ns": frame["state_sample_lateness_ns"],
                "action_source": frame["action_source"],
                "gripper_action_source": frame["gripper_action_source"],
                "action_sequence_id": frame["action_sequence_id"],
                "action_dispatch_timestamp_ns": frame[
                    "action_dispatch_timestamp_ns"
                ],
                "media": frame["media"],
            }
            for frame in frames
        ],
        "notes": {
            "action": "per-frame admitted command target in ecosystem order; observation.state is the feedback state",
            "raw_vs_admitted": "commands[].raw_action plus accepted/failed masks preserve raw vs admitted",
            "media": "offline nearest capture-time reference with signed skew; bytes are fetched separately",
        },
    }
    return ProjectedEpisode(frames, sidecar)


__all__ = [
    "ProjectedEpisode",
    "SealedEpisode",
    "load_sealed_episode",
    "project_episode",
]
