"""Dataset inventory audit over the existing native reader."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..native.reader import NativeDatasetReader


def audit_dataset(root: str | Path, *, verify: bool = True) -> dict[str, Any]:
    """Return a read-only inventory and truth/licence summary for one dataset."""
    reader = NativeDatasetReader(Path(root), verify=verify)
    manifest = reader.manifest
    provenance = reader.provenance
    episodes = list(reader.episodes())
    by_camera: dict[str, int] = {}
    camera_specs = manifest.get("cameras") or []
    for spec in camera_specs:
        key = spec.get("key") if isinstance(spec, dict) else None
        if key:
            by_camera[str(key)] = len(episodes)
    if not by_camera:
        for episode in episodes:
            for name in episode.meta.get("cameras", []) or []:
                by_camera[name] = by_camera.get(name, 0) + 1
    return {
        "schema": "jcheng.learning.experience-audit.v1",
        "dataset_id": reader.dataset_id,
        "root": str(reader.root),
        "root_sha256": reader.root_hash,
        "source_class": manifest.get("source_class"),
        "profile_id": manifest.get("robot", {}).get("adapter_id"),
        "dof": manifest.get("robot", {}).get("dof"),
        "state": {
            "space_id": manifest.get("state", {}).get("space_id"),
            "names": list(manifest.get("state", {}).get("names", [])),
            "truth": manifest.get("state", {}).get("truth"),
            "truth_source": manifest.get("state", {}).get("truth_source"),
        },
        "action": {
            "space_id": manifest.get("action", {}).get("space_id"),
            "kind": manifest.get("action", {}).get("kind"),
            "names": list(manifest.get("action", {}).get("names", [])),
        },
        "timing": manifest.get("timing", {}),
        "episodes": {
            "count": len(episodes),
            "frames": sum(len(e.frames) for e in episodes),
            "by_id": {
                e.episode_id: {
                    "frames": len(e.frames),
                    "task": e.meta.get("task"),
                    "outcome": e.meta.get("outcome", "unknown"),
                }
                for e in episodes
            },
        },
        "cameras": by_camera,
        "camera_specs": camera_specs,
        "license": provenance.get("license", {}),
        "capture": provenance.get("capture", {}),
        "limitations": [
            "inventory only; it does not prove physical accuracy or task success",
            "commanded state is a command cache, not an independent measurement",
        ],
    }
