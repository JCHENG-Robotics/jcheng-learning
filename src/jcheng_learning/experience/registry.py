"""Experiment registry and artifact manifest (no execution)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

STATUSES = ("RUNNING", "COMPLETED", "FAILED", "BLOCKED", "REJECTED", "INCONCLUSIVE")


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class ExperimentRegistry:
    """Append/update a JSON experiment registry with a fixed status vocabulary."""

    def __init__(self, run_id: str, path: str | Path | None = None) -> None:
        self.run_id = run_id
        self.path = Path(path) if path is not None else None
        self._experiments: dict[str, dict[str, Any]] = {}

    def add(self, experiment_id: str, name: str, *, phase: int | str | None = None,
            status: str = "RUNNING", artifacts: list[str] | None = None,
            config: dict | None = None, metrics: dict | None = None) -> dict:
        if status not in STATUSES:
            raise ValueError(f"unknown status {status!r}; expected one of {STATUSES}")
        if experiment_id in self._experiments:
            raise KeyError(f"duplicate experiment {experiment_id}")
        entry = {
            "id": experiment_id,
            "name": name,
            "phase": phase,
            "status": status,
            "artifacts": list(artifacts or []),
            "config": dict(config or {}),
            "metrics": dict(metrics or {}),
        }
        self._experiments[experiment_id] = entry
        return entry

    def update(self, experiment_id: str, *, status: str | None = None,
               artifacts: list[str] | None = None, metrics: dict | None = None) -> dict:
        if experiment_id not in self._experiments:
            raise KeyError(f"unknown experiment {experiment_id}")
        if status is not None:
            if status not in STATUSES:
                raise ValueError(f"unknown status {status!r}; expected one of {STATUSES}")
            self._experiments[experiment_id]["status"] = status
        if artifacts is not None:
            self._experiments[experiment_id]["artifacts"] = list(artifacts)
        if metrics is not None:
            self._experiments[experiment_id]["metrics"].update(metrics)
        return self._experiments[experiment_id]

    def to_dict(self) -> dict:
        return {"schema": "jcheng.learning.experiment-registry.v1", "run_id": self.run_id,
                "experiments": list(self._experiments.values())}

    def save(self, path: str | Path | None = None) -> Path:
        target = Path(path) if path is not None else self.path
        if target is None:
            raise ValueError("no registry path")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2) + "\n")
        return target

    @classmethod
    def load(cls, path: str | Path) -> "ExperimentRegistry":
        data = json.loads(Path(path).read_text())
        reg = cls(str(data.get("run_id", "")), path)
        for entry in data.get("experiments", []):
            reg._experiments[str(entry["id"])] = entry
        return reg


def artifact_manifest(root: str | Path, *, exclude: tuple[str, ...] = ()) -> list[dict]:
    """Hash every file under root, excluding relative paths in `exclude`."""
    root = Path(root)
    rows = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = str(path.relative_to(root))
        if any(rel == e or rel.startswith(e.rstrip("/") + "/") for e in exclude):
            continue
        rows.append({"path": rel, "bytes": path.stat().st_size, "sha256": _sha(path)})
    return rows
