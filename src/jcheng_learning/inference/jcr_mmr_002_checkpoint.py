"""Read-only validation of a JCR-MMR-002 16-D pi0.5 checkpoint.

B3 ``lerobot-jcr-mmr-002`` loads checkpoints whose exported config metadata may declare
32-D state/action while the saved normalizer statistics and action head are
16-D. This module validates the checkpoint **before** any model load:

- the normalizer state/action shapes are 16-D;
- the checkpoint action names are the B3 order ``L7, R7, LG, RG``;
- the feature metadata can be corrected in memory (the checkpoint is not
  rewritten).

It reads ``policy_preprocessor.json``, ``config.json`` and the safetensors
header only; it has no torch/lerobot dependency. The runtime loader still lives
behind the lerobot 0.7.x compatibility boundary.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..jcr_mmr_002_order import (
    JCR_MMR_002_DIM,
    b3_fields_to_ecosystem_names,
    validate_b3_action_names,
)

_MAX_HEADER_BYTES = 10 * 1024 * 1024
_NORMALIZER_STEP = "normalizer_processor"
_STATE_KEY = "observation.state.q01"
_ACTION_KEY = "action.q01"


@dataclass(frozen=True)
class JcrMmr002CheckpointReport:
    checkpoint: Path
    state_dim: int
    action_dim: int
    action_names_b3: tuple[str, ...]
    action_names_ecosystem: tuple[str, ...]
    normalizer_file: Path
    config_file: Path
    feature_shapes_need_correction: bool


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"missing checkpoint file: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return payload


def _safetensors_shapes(path: Path) -> dict[str, tuple[int, ...]]:
    """Read tensor names/shapes from a safetensors header without loading data."""
    try:
        raw = path.read_bytes()
    except FileNotFoundError as exc:
        raise ValueError(f"missing normalizer file: {path}") from exc
    if len(raw) < 8:
        raise ValueError(f"{path} is not a safetensors file")
    header_size = struct.unpack("<Q", raw[:8])[0]
    if header_size > _MAX_HEADER_BYTES or 8 + header_size > len(raw):
        raise ValueError(f"{path} has an invalid safetensors header size")
    try:
        header = json.loads(raw[8 : 8 + header_size].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{path} has an invalid safetensors header") from exc
    if not isinstance(header, dict):
        raise ValueError(f"{path} safetensors header must be an object")
    shapes: dict[str, tuple[int, ...]] = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(info, dict) or "shape" not in info:
            raise ValueError(f"{path}: tensor {name!r} has no shape")
        shape = info["shape"]
        if not isinstance(shape, list) or not all(
            isinstance(item, int) and not isinstance(item, bool) and item >= 0
            for item in shape
        ):
            raise ValueError(f"{path}: tensor {name!r} has an invalid shape")
        shapes[name] = tuple(shape)
    return shapes


def validate_jcr_mmr_002_checkpoint(
    checkpoint: str | Path,
    *,
    expected_dim: int = JCR_MMR_002_DIM,
) -> JcrMmr002CheckpointReport:
    """Validate a JCR-MMR-002 checkpoint and return its metadata report.

    Raises ``ValueError`` when the checkpoint is missing the normalizer/config,
    the normalizer state/action dimensions are not ``expected_dim``, or the
    action names are not the frozen B3 order. Nothing is written.
    """
    root = Path(checkpoint)
    if not root.is_dir():
        raise ValueError(f"checkpoint directory does not exist: {root}")
    root = root.resolve()

    preprocessor_path = root / "policy_preprocessor.json"
    config_path = root / "config.json"
    preprocessor = _read_json(preprocessor_path)
    config = _read_json(config_path)

    step = next(
        (
            item
            for item in preprocessor.get("steps", [])
            if isinstance(item, dict) and item.get("registry_name") == _NORMALIZER_STEP
        ),
        None,
    )
    if step is None or not step.get("state_file"):
        raise ValueError("checkpoint has no normalizer processor statistics")
    normalizer_file = (root / str(step["state_file"])).resolve()
    if not normalizer_file.is_relative_to(root):
        raise ValueError("normalizer state_file escapes the checkpoint directory")

    shapes = _safetensors_shapes(normalizer_file)
    for key in (_STATE_KEY, _ACTION_KEY):
        if key not in shapes:
            raise ValueError(f"normalizer is missing {key}")
        shape = shapes[key]
        if len(shape) != 1:
            raise ValueError(f"normalizer {key} must be 1-D, got {shape}")
        if shape[0] != expected_dim:
            raise ValueError(
                f"normalizer {key} is {shape[0]}-D; JCR-MMR-002 requires {expected_dim}-D"
            )

    raw_names = config.get("action_feature_names")
    if raw_names is None and isinstance(config.get("policy"), dict):
        raw_names = config["policy"].get("action_feature_names")
    if not raw_names:
        raise ValueError("checkpoint has no action_feature_names; cannot verify JCR-MMR-002 order")
    if not isinstance(raw_names, list) or not all(isinstance(item, str) for item in raw_names):
        raise ValueError("action_feature_names must be a list of strings")
    names_b3 = validate_b3_action_names(raw_names)
    names_ecosystem = b3_fields_to_ecosystem_names(names_b3)

    def _shape(features: Any, key: str) -> Any:
        if not isinstance(features, dict):
            return None
        feature = features.get(key)
        return feature.get("shape") if isinstance(feature, dict) else None

    state_shape = _shape(config.get("input_features"), "observation.state")
    action_shape = _shape(config.get("output_features"), "action")
    needs_correction = state_shape != [expected_dim] or action_shape != [expected_dim]

    return JcrMmr002CheckpointReport(
        checkpoint=root,
        state_dim=shapes[_STATE_KEY][0],
        action_dim=shapes[_ACTION_KEY][0],
        action_names_b3=names_b3,
        action_names_ecosystem=names_ecosystem,
        normalizer_file=normalizer_file,
        config_file=config_path,
        feature_shapes_need_correction=needs_correction,
    )


__all__ = ["JcrMmr002CheckpointReport", "validate_jcr_mmr_002_checkpoint"]
