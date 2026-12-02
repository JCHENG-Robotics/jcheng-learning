"""Regression corpus manifests and constraint-aware replay resampling."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from ..native.reader import NativeDatasetReader, Episode
from .motion import episode_arrays, Segment


def _action_sha(action: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(action, dtype=np.float32).tobytes()).hexdigest()


def build_regression_corpus(reader: NativeDatasetReader, out: str | Path, *,
                            selection: Mapping[str, Sequence[int] | None] | None = None,
                            purpose: str = "offline regression corpus") -> dict:
    """Write a manifest that points at immutable episodes; never copy data."""
    out = Path(out)
    episodes: dict[str, Episode] = {e.episode_id: e for e in reader.episodes()}
    chosen = selection or {eid: None for eid in episodes}
    entries = []
    for eid, span in chosen.items():
        if eid not in episodes:
            raise KeyError(f"unknown episode {eid}")
        ep = episodes[eid]
        action, _state, t = episode_arrays(ep)
        start, end = (0, len(action)) if span is None else (int(span[0]), int(span[1]))
        if not (0 <= start < end <= len(action)):
            raise ValueError(f"{eid}: invalid frame span {start}:{end}")
        entries.append({
            "episode_id": eid,
            "start": start,
            "end": end,
            "frames": end - start,
            "t0_s": float(t[start]),
            "t1_s": float(t[end - 1]),
            "action_sha256": _action_sha(action[start:end]),
        })
    manifest = {
        "schema": "jcheng.learning.regression-corpus.v1",
        "dataset_id": reader.dataset_id,
        "root_sha256": reader.root_hash,
        "source_class": reader.manifest.get("source_class"),
        "truth": reader.manifest.get("state", {}).get("truth"),
        "truth_source": reader.manifest.get("state", {}).get("truth_source"),
        "purpose": purpose,
        "episodes": entries,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def resample_for_stream(action: np.ndarray, *, source_hz: float = 25.0,
                        max_step_rad: float = 0.08, max_hz: float = 100.0) -> dict:
    """Resample/time-scale a command trajectory to a per-step bound.

    The runtime's 0.08 rad start-distance rule is treated as a fixed input, not
    a tunable safety limit. The returned `positions` are a playback trajectory;
    `playback_hz` and `time_scale` tell the producer how to pace it.
    """
    action = np.asarray(action, dtype=float)
    if action.ndim != 2 or len(action) < 2:
        raise ValueError("action must be a (T, D) array with T >= 2")
    if source_hz <= 0 or max_hz <= 0 or max_step_rad <= 0:
        raise ValueError("source_hz, max_hz and max_step_rad must be positive")
    step = float(np.abs(np.diff(action, axis=0)).max())
    needed_hz = source_hz * step / max_step_rad if step > 0 else source_hz
    if needed_hz <= max_hz:
        hz = max(source_hz, math.ceil(needed_hz))
        n = max(2, int(round(len(action) * hz / source_hz)))
        src = np.linspace(0, 1, len(action))
        dst = np.linspace(0, 1, n)
        positions = np.stack([np.interp(dst, src, action[:, j]) for j in range(action.shape[1])], axis=1)
        playback_hz = hz
        time_scale = 1.0
    else:
        # Keep the fastest allowed rate and slow the motion down instead of
        # relaxing the 0.08 rad bound.
        playback_hz = max_hz
        n_fast = max(2, int(round(len(action) * max_hz / source_hz)))
        src = np.linspace(0, 1, len(action))
        dst = np.linspace(0, 1, n_fast)
        fast = np.stack([np.interp(dst, src, action[:, j]) for j in range(action.shape[1])], axis=1)
        fast_step = float(np.abs(np.diff(fast, axis=0)).max())
        time_scale = max(1.0, fast_step / max_step_rad)
        n = max(2, int(round(n_fast * time_scale)))
        dst2 = np.linspace(0, 1, n)
        positions = np.stack([np.interp(dst2, np.linspace(0, 1, n_fast), fast[:, j])
                              for j in range(fast.shape[1])], axis=1)
    return {
        "schema": "jcheng.learning.stream-resample.v1",
        "positions": positions,
        "source_hz": source_hz,
        "playback_hz": float(playback_hz),
        "time_scale": float(time_scale),
        "source_max_step_rad": step,
        "output_max_step_rad": float(np.abs(np.diff(positions, axis=0)).max()),
        "max_step_rad": max_step_rad,
        "duration_s": float(len(positions) / playback_hz),
        "limiting_rule": "per-step <= max_step_rad; the limit is not relaxed",
    }
