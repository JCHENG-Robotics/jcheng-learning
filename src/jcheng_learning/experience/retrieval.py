"""Cross-episode historical-experience retrieval for next-action prediction.

The question is narrow and falsifiable: can a state retrieved from *other*
episodes predict a future commanded action better than carrying the current
command forward (zero-order hold)? No failure labels or phase labels are used;
they do not exist in the shipped native dataset.

Only the training split contributes neighbours. Validation selects ``k`` and
the test split is evaluated once with the frozen choice.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .splits import SplitError


class RetrievalError(ValueError):
    """The retrieval request or dataset is invalid."""


@dataclass(frozen=True)
class EpisodeArrays:
    states: np.ndarray
    actions: np.ndarray


def load_episode_arrays(root: str | Path, episode_id: str) -> EpisodeArrays:
    path = Path(root) / "episodes" / episode_id / "frames.jsonl"
    if not path.is_file():
        raise RetrievalError(f"{path}: missing")
    states: list[list[float]] = []
    actions: list[list[float]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        if payload.get("valid") is False:
            continue
        observation = payload.get("observation") or {}
        action = payload.get("action") or {}
        state = observation.get("state")
        values = action.get("values")
        if not isinstance(state, list) or not isinstance(values, list):
            continue
        states.append([float(value) for value in state])
        actions.append([float(value) for value in values])
    if len(states) < 10:
        raise RetrievalError(f"{episode_id}: too few valid frames")
    state_array = np.asarray(states, dtype=float)
    action_array = np.asarray(actions, dtype=float)
    if state_array.shape[1] != action_array.shape[1]:
        raise RetrievalError(f"{episode_id}: state/action dimension mismatch")
    return EpisodeArrays(state_array, action_array)


def load_episodes(root: str | Path, episode_ids: Iterable[str]) -> dict[str, EpisodeArrays]:
    return {episode_id: load_episode_arrays(root, episode_id) for episode_id in episode_ids}


class RetrievalIndex:
    """A flat nearest-state index over the training episodes only."""

    def __init__(self, episodes: Mapping[str, EpisodeArrays], *, stride: int = 2) -> None:
        if not episodes:
            raise RetrievalError("retrieval index needs at least one episode")
        if stride < 1:
            raise RetrievalError("stride must be >= 1")
        self.episode_ids = sorted(episodes)
        self._episodes = episodes
        states = []
        targets: dict[int, list[np.ndarray]] = {}
        horizons = (1, 8)
        for episode_id in self.episode_ids:
            data = episodes[episode_id]
            positions = list(range(0, len(data.states), stride))
            states.append(data.states[positions])
            for horizon in horizons:
                rows = []
                for position in positions:
                    target = min(position + horizon, len(data.actions) - 1)
                    rows.append(data.actions[target])
                targets.setdefault(horizon, []).append(np.asarray(rows, dtype=float))
        self.states = np.concatenate(states, axis=0)
        self.mean = self.states.mean(axis=0)
        std = self.states.std(axis=0)
        self.std = np.where(std < 1e-9, 1.0, std)
        self.targets = {horizon: np.concatenate(rows, axis=0) for horizon, rows in targets.items()}
        self.mean_action = np.mean(
            [episode.actions.mean(axis=0) for episode in episodes.values()], axis=0
        )

    @property
    def horizon_supported(self) -> tuple[int, ...]:
        return tuple(sorted(self.targets))

    def nearest(self, queries: np.ndarray, k: int) -> np.ndarray:
        if k < 1:
            raise RetrievalError("k must be >= 1")
        normalized = (self.states - self.mean) / self.std
        query = (queries - self.mean) / self.std
        # Squared Euclidean distance without a (queries x states x dims) tensor.
        distances = (
            np.sum(query * query, axis=1)[:, None]
            + np.sum(normalized * normalized, axis=1)[None, :]
            - 2.0 * query @ normalized.T
        )
        k = min(k, self.states.shape[0])
        # Stable ordering: distance first, then index, so ties are deterministic.
        order = np.lexsort((np.arange(distances.shape[1])[None, :].repeat(len(query), axis=0), distances), axis=1)
        return order[:, :k]

    def predict(self, queries: np.ndarray, *, k: int, horizon: int) -> np.ndarray:
        if horizon not in self.targets:
            raise RetrievalError(f"horizon {horizon} is not supported")
        neighbours = self.nearest(queries, k)
        targets = self.targets[horizon]
        return targets[neighbours].mean(axis=1)


def episode_errors(
    predictions: np.ndarray, targets: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    absolute = np.abs(predictions - targets)
    arm = absolute[:, :6].mean(axis=1)
    gripper = absolute[:, 6]
    return arm, gripper


def evaluate(
    root: str | Path,
    *,
    train_ids: Sequence[str],
    test_ids: Sequence[str],
    k: int,
    horizon: int,
    stride: int,
    query_stride: int = 5,
) -> dict[str, Any]:
    """Evaluate retrieval, zero-order hold and train-mean on the test episodes."""

    train = load_episodes(root, train_ids)
    test = load_episodes(root, test_ids)
    index = RetrievalIndex(train, stride=stride)
    per_episode: dict[str, dict[str, float]] = {}
    for episode_id, data in test.items():
        positions = [position for position in range(0, len(data.states) - horizon, query_stride)]
        if not positions:
            continue
        queries = data.states[positions]
        targets = data.actions[[position + horizon for position in positions]]
        retrieval = index.predict(queries, k=k, horizon=horizon)
        zoh = data.actions[positions]
        mean_action = np.repeat(index.mean_action[None, :], len(positions), axis=0)
        retrieval_arm, retrieval_grip = episode_errors(retrieval, targets)
        zoh_arm, zoh_grip = episode_errors(zoh, targets)
        mean_arm, mean_grip = episode_errors(mean_action, targets)
        per_episode[episode_id] = {
            "frames": len(positions),
            "retrieval_arm_mae_rad": float(retrieval_arm.mean()),
            "retrieval_gripper_mae_m": float(retrieval_grip.mean()),
            "zoh_arm_mae_rad": float(zoh_arm.mean()),
            "zoh_gripper_mae_m": float(zoh_grip.mean()),
            "mean_arm_mae_rad": float(mean_arm.mean()),
            "mean_gripper_mae_m": float(mean_grip.mean()),
        }
    if not per_episode:
        raise RetrievalError("no test episode produced a query")
    return {
        "horizon": horizon,
        "k": k,
        "stride": stride,
        "query_stride": query_stride,
        "train_episodes": len(train_ids),
        "test_episodes": len(per_episode),
        "index_states": int(index.states.shape[0]),
        "per_episode": per_episode,
        "aggregate": {
            key: float(np.mean([row[key] for row in per_episode.values()]))
            for key in next(iter(per_episode.values()))
            if key != "frames"
        },
    }


def bootstrap_episode_ci(
    values: Sequence[float], *, seed: int = 0, resamples: int = 10000
) -> dict[str, float]:
    if len(values) < 2:
        raise RetrievalError("bootstrap needs at least two episodes")
    rng = np.random.default_rng(seed)
    data = np.asarray(values, dtype=float)
    draws = rng.choice(data, size=(resamples, len(data)), replace=True).mean(axis=1)
    return {
        "mean": float(data.mean()),
        "ci95_low": float(np.percentile(draws, 2.5)),
        "ci95_high": float(np.percentile(draws, 97.5)),
    }


def paired_episode_delta(
    retrieval: Mapping[str, Mapping[str, float]],
    baseline: Mapping[str, Mapping[str, float]],
    *,
    field: str,
    seed: int = 0,
    resamples: int = 10000,
) -> dict[str, float]:
    shared = sorted(set(retrieval) & set(baseline))
    if len(shared) < 2:
        raise RetrievalError("fewer than two paired episodes")
    deltas = [retrieval[episode][field] - baseline[episode][field] for episode in shared]
    stats = bootstrap_episode_ci(deltas, seed=seed, resamples=resamples)
    stats["episodes"] = len(shared)
    return stats
