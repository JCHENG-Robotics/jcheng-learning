"""Motion statistics and deterministic segmentation (numpy only)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

from ..native.reader import Episode


def episode_arrays(episode: Episode) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (action, state, t_seconds) arrays for one episode."""
    action = np.array([frame["action"]["values"] for frame in episode.frames], dtype=float)
    state = np.array([frame["observation"]["state"] for frame in episode.frames], dtype=float)
    t_ns = np.array([int(frame["t_ns"]) for frame in episode.frames], dtype=np.int64)
    t = (t_ns - t_ns[0]) / 1e9
    return action, state, t


@dataclass(frozen=True)
class Segment:
    episode_id: str
    start: int
    end: int  # exclusive

    @property
    def frames(self) -> int:
        return self.end - self.start


def _dt(t: np.ndarray, fallback: float = 0.04) -> float:
    if len(t) < 2:
        return fallback
    d = float(np.median(np.diff(t)))
    return d if d > 1e-9 else fallback


def motion_statistics(episodes: Iterable[Episode]) -> dict:
    """Per-dimension action/state statistics and derived rates.

    Velocity/acceleration/jerk are finite differences of the recorded command
    target. They are not measured dynamics.
    """
    actions, states, dts = [], [], []
    for ep in episodes:
        a, s, t = episode_arrays(ep)
        actions.append(a)
        states.append(s)
        dts.append(_dt(t))
    if not actions:
        raise ValueError("at least one episode is required")
    a = np.concatenate(actions)
    s = np.concatenate(states)
    dt = float(np.median(dts))
    v = np.diff(a, axis=0) / dt
    acc = np.diff(v, axis=0) / dt
    jerk = np.diff(acc, axis=0) / dt
    q = [1, 5, 50, 95, 99]

    def dim_stats(x: np.ndarray) -> dict:
        return {
            "min": float(x.min()), "p1": float(np.percentile(x, 1)), "p5": float(np.percentile(x, 5)),
            "p50": float(np.percentile(x, 50)), "p95": float(np.percentile(x, 95)),
            "p99": float(np.percentile(x, 99)), "max": float(x.max()),
            "mean": float(x.mean()), "std": float(x.std()),
        }

    return {
        "schema": "jcheng.learning.motion-statistics.v1",
        "frames": int(len(a)),
        "dims": int(a.shape[1]),
        "dt_median_s": dt,
        "action": [dim_stats(a[:, i]) for i in range(a.shape[1])],
        "state": [dim_stats(s[:, i]) for i in range(s.shape[1])],
        "velocity_abs": {"p50": float(np.percentile(np.abs(v), 50)),
                         "p95": float(np.percentile(np.abs(v), 95)),
                         "p99": float(np.percentile(np.abs(v), 99)),
                         "max": float(np.abs(v).max())},
        "acceleration_abs": {"p95": float(np.percentile(np.abs(acc), 95)),
                             "p99": float(np.percentile(np.abs(acc), 99)),
                             "max": float(np.abs(acc).max())},
        "jerk_abs": {"p95": float(np.percentile(np.abs(jerk), 95)),
                     "p99": float(np.percentile(np.abs(jerk), 99)),
                     "max": float(np.abs(jerk).max())},
        "truth": "finite differences of the recorded command target; not measured dynamics",
    }


def segment_episode(episode: Episode, *, speed_threshold: float = 0.10,
                    min_frames: int = 3) -> list[Segment]:
    """Deterministic rest/motion segmentation.

    This is the dependency-free baseline. It is deliberately simple; advanced
    change-point backends belong in an optional extra, not in the core.
    """
    action, _state, t = episode_arrays(episode)
    if len(action) < 2:
        return [Segment(episode.episode_id, 0, len(action))]
    dt = _dt(t)
    speed = np.linalg.norm(np.diff(action, axis=0), axis=1) / dt
    moving = speed > speed_threshold
    segments: list[Segment] = []
    start = 0
    for i in range(1, len(moving)):
        if moving[i] != moving[i - 1]:
            segments.append(Segment(episode.episode_id, start, i))
            start = i
    segments.append(Segment(episode.episode_id, start, len(action)))
    merged: list[Segment] = []
    for seg in segments:
        if merged and seg.frames < min_frames:
            prev = merged[-1]
            merged[-1] = Segment(seg.episode_id, prev.start, seg.end)
        else:
            merged.append(seg)
    return [s for s in merged if s.frames >= min_frames] or [Segment(episode.episode_id, 0, len(action))]


def episode_features(episode: Episode) -> dict:
    """Compact anomaly/quality features for one episode."""
    action, state, t = episode_arrays(episode)
    dt = _dt(t)
    v = np.diff(action, axis=0) / dt if len(action) > 1 else np.zeros((1, action.shape[1]))
    acc = np.diff(v, axis=0) / dt if len(v) > 1 else np.zeros((1, v.shape[1]))
    jerk = np.diff(acc, axis=0) / dt if len(acc) > 1 else np.zeros((1, acc.shape[1]))
    speed = np.linalg.norm(v, axis=1)
    return {
        "episode_id": episode.episode_id,
        "frames": int(len(action)),
        "duration_s": float(t[-1]) if len(t) else 0.0,
        "path_len": float(np.abs(np.diff(action, axis=0)).sum()) if len(action) > 1 else 0.0,
        "speed_p95": float(np.percentile(speed, 95)),
        "speed_max": float(speed.max()),
        "jerk_rms": float(math.sqrt(float(np.mean(jerk ** 2)))),
        "rest_frac": float((speed < 0.02).mean()),
        "action_state_gap_median": float(np.median(np.abs(action - state))),
        "gap_gt_100ms": int((np.diff(t) > 0.1).sum()),
    }


def flag_anomalies(features: Sequence[dict], *, z_threshold: float = 3.5) -> list[dict]:
    """Robust z-score flags over episode features; explanatory only."""
    if not features:
        return []
    keys = ["path_len", "speed_max", "jerk_rms", "duration_s"]
    med, mad = {}, {}
    for k in keys:
        vals = np.array([float(f[k]) for f in features])
        med[k] = float(np.median(vals))
        mad[k] = float(np.median(np.abs(vals - med[k]))) or 1.0
    out = []
    for f in features:
        z = {k: 0.6745 * (float(f[k]) - med[k]) / mad[k] for k in keys}
        score = max(abs(x) for x in z.values())
        reasons = [k for k, x in z.items() if abs(x) > z_threshold]
        if f["gap_gt_100ms"]:
            reasons.append("timestamp gaps >100 ms")
        out.append({"episode_id": f["episode_id"], "score": round(score, 3),
                    "flagged": bool(score > z_threshold or reasons), "reasons": reasons})
    return out
