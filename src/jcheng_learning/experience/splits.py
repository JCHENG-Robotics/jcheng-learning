"""Leakage-safe dataset splits for the OCU historical-experience workstream.

A split is made over *groups*, not frames. Groups can be episodes, contiguous
time blocks or near-duplicate clusters. Training, validation and test episode
sets are disjoint by construction, and the manifest records the overlap,
group-leakage and cross-split near-duplicate checks that were actually run.

The native PiPER dataset has one session, one device and one scene, so a
session-held-out split is not available. That limitation is recorded rather
than simulated.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import yaml

SPLIT_SCHEMA = "jcheng.split_manifest.v1"
MODES = ("episode", "time_block", "near_duplicate")


class SplitError(ValueError):
    """The split request or the resulting manifest is invalid."""


def load_episode_manifest(root: str | Path) -> list[dict[str, Any]]:
    manifest = yaml.safe_load((Path(root) / "dataset.yaml").read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("schema") != "jcheng.dataset.v1":
        raise SplitError(f"{root}: not a jcheng.dataset.v1 root")
    episodes = manifest.get("episodes") or []
    if not isinstance(episodes, list) or not episodes:
        raise SplitError(f"{root}: no episodes")
    enriched = []
    for item in episodes:
        episode = dict(item)
        meta_path = Path(root) / "episodes" / str(episode["id"]) / "meta.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(meta, dict):
                for key, value in meta.items():
                    episode.setdefault(key, value)
        enriched.append(episode)
    return enriched


def dataset_fingerprint(root: str | Path) -> str:
    sums = Path(root) / "SHA256SUMS"
    if not sums.is_file():
        raise SplitError(f"{root}: no SHA256SUMS")
    return "sha256:" + hashlib.sha256(sums.read_bytes()).hexdigest()


def episode_state_trace(root: str | Path, episode_id: str, *, stride: int = 10) -> np.ndarray:
    path = Path(root) / "episodes" / episode_id / "frames.jsonl"
    if not path.is_file():
        raise SplitError(f"{path}: missing frames.jsonl")
    states = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        if number % stride:
            continue
        payload = json.loads(line)
        state = (payload.get("observation") or {}).get("state")
        if isinstance(state, list) and state:
            states.append([float(value) for value in state])
    if len(states) < 2:
        raise SplitError(f"{episode_id}: too few state samples")
    return np.asarray(states, dtype=float)


def _resample(trace: np.ndarray, points: int = 16) -> np.ndarray:
    if len(trace) == points:
        return trace
    source = np.linspace(0.0, 1.0, len(trace))
    target = np.linspace(0.0, 1.0, points)
    return np.stack([np.interp(target, source, trace[:, dim]) for dim in range(trace.shape[1])], axis=1)


def _distance(a: np.ndarray, b: np.ndarray) -> float:
    first, second = _resample(a), _resample(b)
    return float(np.mean(np.abs(first - second)))


def near_duplicate_pairs(
    traces: Mapping[str, np.ndarray], *, threshold: float = 0.02
) -> list[tuple[str, str, float]]:
    """Pairs of episodes whose downsampled state traces differ by < threshold."""

    ids = sorted(traces)
    pairs: list[tuple[str, str, float]] = []
    for left in range(len(ids)):
        for right in range(left + 1, len(ids)):
            distance = _distance(traces[ids[left]], traces[ids[right]])
            if distance < threshold:
                pairs.append((ids[left], ids[right], distance))
    return pairs


def _union_find(items: Sequence[str], pairs: Sequence[tuple[str, str, float]]) -> dict[str, str]:
    parent = {item: item for item in items}

    def find(item: str) -> str:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    for left, right, _ in pairs:
        a, b = find(left), find(right)
        if a != b:
            parent[max(a, b)] = min(a, b)
    groups: dict[str, list[str]] = {}
    for item in items:
        groups.setdefault(find(item), []).append(item)
    return {root: members for root, members in groups.items()}


def build_groups(
    episodes: Sequence[Mapping[str, Any]],
    *,
    mode: str,
    root: str | Path | None = None,
    threshold: float = 0.02,
    block_size: int = 5,
) -> list[list[str]]:
    ids = [str(episode["id"]) for episode in episodes]
    if mode not in MODES:
        raise SplitError(f"mode must be one of {MODES}")
    if mode == "episode":
        return [[episode_id] for episode_id in ids]
    if mode == "time_block":
        ordered = sorted(episodes, key=lambda item: (int(item.get("start_ns", 0)), str(item["id"])))
        ordered_ids = [str(item["id"]) for item in ordered]
        return [ordered_ids[index : index + block_size] for index in range(0, len(ordered_ids), block_size)]
    if root is None:
        raise SplitError("near_duplicate mode needs the dataset root")
    traces = {episode_id: episode_state_trace(root, episode_id) for episode_id in ids}
    pairs = near_duplicate_pairs(traces, threshold=threshold)
    grouped = _union_find(ids, pairs)
    return [sorted(members) for members in grouped.values()]


def assign_groups(
    groups: Sequence[Sequence[str]], *, seed: int, ratios: tuple[float, float, float] = (0.7, 0.15, 0.15)
) -> dict[str, list[str]]:
    if abs(sum(ratios) - 1.0) > 1e-9 or any(value <= 0.0 for value in ratios):
        raise SplitError("ratios must be positive and sum to 1")
    if len(groups) < 3:
        raise SplitError("at least three groups are needed for train/validation/test")
    ordered = sorted(groups, key=lambda group: hashlib.sha256(f"{seed}:{group[0]}".encode()).hexdigest())
    total = sum(len(group) for group in ordered)
    if total < 3:
        raise SplitError("at least three episodes are needed")
    names = ("train", "validation", "test")
    # Seed every split with one group, then fill whichever split is furthest
    # below its target. This keeps all three non-empty even when groups are
    # coarse time blocks.
    out: dict[str, list[str]] = {name: list(group) for name, group in zip(names, ordered[:3])}
    for group in ordered[3:]:
        deficits = {
            name: ratios[index] * total - len(out[name]) for index, name in enumerate(names)
        }
        target = max(names, key=lambda name: (deficits[name], -names.index(name)))
        out[target].extend(group)
    if any(not out[name] for name in names):
        raise SplitError("a split is empty")
    return {name: sorted(ids) for name, ids in out.items()}


def build_manifest(
    root: str | Path,
    *,
    mode: str = "episode",
    seed: int = 0,
    ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
    threshold: float = 0.02,
    block_size: int = 5,
) -> dict[str, Any]:
    root = Path(root)
    episodes = load_episode_manifest(root)
    groups = build_groups(episodes, mode=mode, root=root, threshold=threshold, block_size=block_size)
    assignment = assign_groups(groups, seed=seed, ratios=ratios)
    split_of = {episode_id: name for name, ids in assignment.items() for episode_id in ids}
    group_of = {episode_id: index for index, group in enumerate(groups) for episode_id in group}
    group_names = {
        "train": {group_of[episode_id] for episode_id in assignment["train"]},
        "validation": {group_of[episode_id] for episode_id in assignment["validation"]},
        "test": {group_of[episode_id] for episode_id in assignment["test"]},
    }
    cross_group = (
        (group_names["train"] & group_names["validation"])
        | (group_names["train"] & group_names["test"])
        | (group_names["validation"] & group_names["test"])
    )
    pairs = []
    if mode == "near_duplicate":
        pairs = near_duplicate_pairs(
            {episode["id"]: episode_state_trace(root, episode["id"]) for episode in episodes},
            threshold=threshold,
        )
    cross_pairs = [
        {"a": a, "b": b, "distance": distance}
        for a, b, distance in pairs
        if split_of.get(a) != split_of.get(b)
    ]
    session_ids = {episode.get("operator_session_id") for episode in episodes if episode.get("operator_session_id")}
    manifest: dict[str, Any] = {
        "schema": SPLIT_SCHEMA,
        "dataset_id": root.name,
        "dataset_fingerprint": dataset_fingerprint(root),
        "mode": mode,
        "seed": seed,
        "ratios": list(ratios),
        "near_duplicate_threshold": threshold if mode == "near_duplicate" else None,
        "block_size": block_size if mode == "time_block" else None,
        "groups": [{"group": index, "episodes": sorted(group)} for index, group in enumerate(groups)],
        "splits": assignment,
        "counts": {name: len(ids) for name, ids in assignment.items()},
        "exclusions": [],
        "leakage_checks": {
            "episode_overlap": sorted(
                (set(assignment["train"]) & set(assignment["validation"]))
                | (set(assignment["train"]) & set(assignment["test"]))
                | (set(assignment["validation"]) & set(assignment["test"]))
            ),
            "group_overlap": sorted(str(item) for item in cross_group),
            "cross_split_near_duplicates": cross_pairs,
        },
        "grouping_availability": {
            "episode": True,
            "time_block": True,
            "near_duplicate": True,
            "session": len(session_ids) > 1,
            "device": False,
            "scene": False,
            "operator": len({episode.get("operator_session_id") for episode in episodes}) > 1,
        },
        "notes": [
            "Native PiPER metadata carries no dataset-level session/device/scene id; "
            "only one operator_session_id is present, so session- and scene-held-out "
            "splits are NOT_APPLICABLE for this dataset.",
            "The split unit is the group; frames are never assigned individually.",
        ],
    }
    blob = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    manifest["manifest_hash"] = "sha256:" + hashlib.sha256(blob).hexdigest()
    return manifest


def write_manifest(manifest: Mapping[str, Any], path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return target
