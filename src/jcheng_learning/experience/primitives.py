"""Candidate motion-primitive discovery (optional scikit-learn backend).

The result is a candidate library only. Nothing here is an executable skill,
a production registration or a task-success label.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Sequence

import numpy as np

from ..native.reader import Episode
from .motion import Segment, episode_arrays


class ExperienceDependencyError(RuntimeError):
    """Raised when the optional clustering backend is not installed."""


def _resample(x: np.ndarray, n: int = 16) -> np.ndarray:
    if len(x) == n:
        return x
    src = np.linspace(0, 1, len(x))
    dst = np.linspace(0, 1, n)
    return np.stack([np.interp(dst, src, x[:, j]) for j in range(x.shape[1])], axis=1)


def _features(action: np.ndarray, state: np.ndarray, seg: Segment, dt: float,
              profile_gripper: bool) -> tuple[np.ndarray, dict]:
    a = action[seg.start:seg.end]
    s = state[seg.start:seg.end]
    v = np.diff(a, axis=0) / dt if len(a) > 1 else np.zeros((1, a.shape[1]))
    path = float(np.abs(np.diff(a, axis=0)).sum()) if len(a) > 1 else 0.0
    disp = float(np.linalg.norm(a[-1] - a[0])) if len(a) else 0.0
    speed = np.linalg.norm(v, axis=1)
    grip = float(a[-1, -1] - a[0, -1]) if profile_gripper and a.shape[1] else 0.0
    scalars = np.array([seg.frames * dt, path, disp, float(speed.mean()),
                        float(speed.max()), grip], dtype=float)
    shape = (_resample(a, 16) - a[0]).ravel()
    return shape, {"duration_s": seg.frames * dt, "path_len": path, "displacement": disp,
                   "mean_speed": float(speed.mean()), "max_speed": float(speed.max()),
                   "gripper_delta": grip,
                   "action_state_gap_median": float(np.median(np.abs(a - s)))}


def discover_candidates(episodes: Sequence[Episode], segments: Sequence[Segment], *,
                        k: int = 8, seed: int = 0) -> dict:
    """Cluster segment shapes into a candidate library (KMeans).

    Requires the optional `experience` extra (scikit-learn).
    """
    try:
        from sklearn.cluster import KMeans
    except Exception as exc:  # noqa: BLE001
        raise ExperienceDependencyError(
            "candidate primitive discovery requires scikit-learn; install the 'experience' extra"
        ) from exc
    if k < 2:
        raise ValueError("k must be >= 2")
    by_id = {e.episode_id: e for e in episodes}
    usable = [s for s in segments if s.episode_id in by_id and s.frames >= 2]
    if len(usable) < k:
        raise ValueError(f"need at least k={k} segments, got {len(usable)}")
    arrays = {}
    for eid in {s.episode_id for s in usable}:
        arrays[eid] = episode_arrays(by_id[eid])
    rows, metas = [], []
    for seg in usable:
        action, state, t = arrays[seg.episode_id]
        dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.04
        shape, meta = _features(action, state, seg, dt or 0.04, True)
        meta.update({"episode_id": seg.episode_id, "start": seg.start, "end": seg.end})
        rows.append(np.concatenate([shape, meta_scalars(meta)]))
        metas.append(meta)
    x = np.stack(rows)
    model = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(x)
    labels = model.labels_
    candidates = []
    for c in range(k):
        idx = np.where(labels == c)[0]
        if len(idx) == 0:
            continue
        center = x[idx].mean(axis=0)
        medoid = int(idx[np.argmin(np.linalg.norm(x[idx] - center, axis=1))])
        m = metas[medoid]
        candidates.append({
            "skill_id": f"MP-{c + 1:03d}",
            "status": "candidate",
            "instances": int(len(idx)),
            "frequency": round(float(len(idx) / len(usable)), 4),
            "mean_duration_s": round(float(np.mean([metas[i]["duration_s"] for i in idx])), 3),
            "mean_path_len": round(float(np.mean([metas[i]["path_len"] for i in idx])), 4),
            "mean_gripper_delta": round(float(np.mean([metas[i]["gripper_delta"] for i in idx])), 4),
            "representative": f"{m['episode_id']}@{m['start']}-{m['end']}",
            "sources_sample": [f"{metas[i]['episode_id']}@{metas[i]['start']}-{metas[i]['end']}"
                               for i in idx[:8]],
            "applicable_devices": ["source dataset profile only"],
            "known_limits": ["candidate only; not an executable production skill",
                             "joint-space shape; no task-frame or object semantics"],
        })
    return {
        "schema": "jcheng.learning.candidate-primitive-library.v1",
        "status": "candidate-only",
        "method": {"backend": "sklearn.cluster.KMeans", "k": k, "seed": seed,
                   "segments": len(usable)},
        "candidates": candidates,
    }


def meta_scalars(meta: dict) -> np.ndarray:
    return np.array([meta["duration_s"], meta["path_len"], meta["displacement"],
                     meta["mean_speed"], meta["max_speed"], meta["gripper_delta"]], dtype=float)
