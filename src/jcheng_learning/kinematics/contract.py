"""Candidate canonical kinematic-state contract for KIC G1.1/G2R.

This is a repository-local, versioned contract used by the KIC tools.  It is
not a published cross-repository interface until the normal interfaces review
promotes it.  The contract exists so a raw recorder value, a normalized value,
a model value and a physical measurement cannot be silently conflated.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

SCHEMA = "jcheng.kinematic.state.v1"
ALLOWED_UNITS = {
    "revolute": ("rad", "rad/s"),
    "continuous": ("rad", "rad/s"),
    "prismatic": ("m", "m/s"),
}


class ContractError(ValueError):
    """Raised when a kinematic state violates the contract."""


@dataclass(frozen=True)
class JointLimitSet:
    """One named limit layer; layers are not forced to be identical."""

    name: str
    lower: tuple[float, ...]
    upper: tuple[float, ...]
    units: tuple[str, ...]
    source: str
    revision: str
    status: str

    def __post_init__(self) -> None:
        if not self.name or not self.source or not self.revision:
            raise ContractError("limit layer needs name, source and revision")
        if len(self.lower) != len(self.upper) or len(self.lower) != len(self.units):
            raise ContractError("limit layer arrays must have equal length")
        if any(lower > upper for lower, upper in zip(self.lower, self.upper)):
            raise ContractError("limit lower exceeds upper")
        if self.status not in {"DOCUMENTED", "MEASURED", "INFERRED", "AMBIGUOUS", "UNKNOWN"}:
            raise ContractError(f"unknown limit status {self.status!r}")

    def contains(self, positions: Sequence[float]) -> tuple[bool, ...]:
        return tuple(
            lower - 1e-12 <= value <= upper + 1e-12
            for value, lower, upper in zip(positions, self.lower, self.upper)
        )


@dataclass(frozen=True)
class FrameTransform:
    """A parent-to-child rigid transform in metres/radians (REP-103)."""

    parent: str
    child: str
    xyz: tuple[float, float, float]
    rpy: tuple[float, float, float]
    convention: str = "REP-103 fixed-axis RPY; T_parent_child"
    status: str = "UNKNOWN"

    def __post_init__(self) -> None:
        if not self.parent or not self.child:
            raise ContractError("frame names must be non-empty")
        if not all(math.isfinite(value) for value in (*self.xyz, *self.rpy)):
            raise ContractError("frame transform values must be finite")
        if self.status not in {"DOCUMENTED", "MEASURED", "INFERRED", "AMBIGUOUS", "UNKNOWN"}:
            raise ContractError(f"unknown frame status {self.status!r}")

    def matrix(self) -> np.ndarray:
        roll, pitch, yaw = self.rpy
        cr, sr = math.cos(roll), math.sin(roll)
        cp, sp = math.cos(pitch), math.sin(pitch)
        cy, sy = math.cos(yaw), math.sin(yaw)
        result = np.eye(4)
        result[:3, :3] = [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
        result[:3, 3] = self.xyz
        return result


@dataclass(frozen=True)
class CanonicalJointState:
    """One timestamped canonical joint state with provenance."""

    sequence: int
    timestamp_ns: int
    clock_domain: str
    frame_id: str
    names: tuple[str, ...]
    positions: tuple[float, ...]
    velocities: tuple[float, ...]
    units: tuple[str, ...]
    joint_types: tuple[str, ...]
    signs: tuple[int, ...]
    zero_offsets: tuple[float, ...]
    limits: tuple[JointLimitSet, ...]
    calibration_id: str
    calibration_revision: str
    model_id: str
    model_revision: str
    source: str
    provenance: Mapping[str, Any]
    valid: bool = True
    schema: str = SCHEMA
    raw_scales: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if self.schema != SCHEMA:
            raise ContractError(f"unsupported schema {self.schema!r}")
        count = len(self.names)
        if count == 0:
            raise ContractError("joint state must have at least one joint")
        for label, values in (
            ("positions", self.positions),
            ("velocities", self.velocities),
            ("units", self.units),
            ("joint_types", self.joint_types),
            ("signs", self.signs),
            ("zero_offsets", self.zero_offsets),
        ):
            if len(values) != count:
                raise ContractError(f"{label} length {len(values)} != {count}")
        if len(set(self.names)) != count:
            raise ContractError("joint names must be unique")
        if self.sequence < 0 or self.timestamp_ns < 0:
            raise ContractError("sequence and timestamp_ns must be non-negative")
        if not self.clock_domain or not self.frame_id:
            raise ContractError("clock_domain and frame_id are required")
        if not self.calibration_id or not self.calibration_revision:
            raise ContractError("calibration id/revision are required")
        if not self.model_id or not self.model_revision:
            raise ContractError("model id/revision are required")
        if not self.source:
            raise ContractError("source is required")
        for kind in self.joint_types:
            if kind not in ALLOWED_UNITS:
                raise ContractError(f"unknown joint type {kind!r}")
        velocity_units = self._velocity_units()
        for index, (name, kind, unit, velocity_unit, sign, offset) in enumerate(
            zip(self.names, self.joint_types, self.units, velocity_units, self.signs, self.zero_offsets)
        ):
            expected_position, expected_velocity = ALLOWED_UNITS[kind]
            if unit != expected_position or velocity_unit != expected_velocity:
                raise ContractError(
                    f"{name}: expected {expected_position}/{expected_velocity}, got {unit}/{velocity_unit}"
                )
            if sign not in (-1, 1):
                raise ContractError(f"{name}: sign must be +1 or -1")
            if not math.isfinite(self.positions[index]) or not math.isfinite(self.velocities[index]):
                raise ContractError(f"{name}: non-finite position/velocity")
            if not math.isfinite(offset):
                raise ContractError(f"{name}: non-finite zero offset")
        if not all(len(layer.lower) == count for layer in self.limits):
            raise ContractError("each limit layer must cover every joint")
        if any(layer.units != self.units for layer in self.limits):
            raise ContractError("limit layer units must match the corresponding state units")
        if self.raw_scales is not None and (
            len(self.raw_scales) != count or not all(math.isfinite(value) and value > 0 for value in self.raw_scales)
        ):
            raise ContractError("raw_scales must contain one finite positive value per joint")
        if not isinstance(self.provenance, Mapping) or not self.provenance:
            raise ContractError("provenance must be a non-empty mapping")
        # Round-trip through JSON so a state can always be serialized.
        json.dumps(self.to_dict(), sort_keys=True)

    def _velocity_units(self) -> tuple[str, ...]:
        return tuple(ALLOWED_UNITS[kind][1] for kind in self.joint_types)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "sequence": self.sequence,
            "timestamp_ns": self.timestamp_ns,
            "clock_domain": self.clock_domain,
            "frame_id": self.frame_id,
            "joint_names": list(self.names),
            "positions": list(self.positions),
            "velocities": list(self.velocities),
            "units": list(self.units),
            "joint_types": list(self.joint_types),
            "signs": list(self.signs),
            "zero_offsets": list(self.zero_offsets),
            **({"raw_scales": list(self.raw_scales)} if self.raw_scales is not None else {}),
            "limits": [
                {
                    "name": layer.name,
                    "lower": list(layer.lower),
                    "upper": list(layer.upper),
                    "units": list(layer.units),
                    "source": layer.source,
                    "revision": layer.revision,
                    "status": layer.status,
                }
                for layer in self.limits
            ],
            "calibration_id": self.calibration_id,
            "calibration_revision": self.calibration_revision,
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "source": self.source,
            "provenance": dict(self.provenance),
            "valid": self.valid,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CanonicalJointState":
        if payload.get("schema") != SCHEMA:
            raise ContractError(f"unsupported schema {payload.get('schema')!r}")
        limits = tuple(
            JointLimitSet(
                name=item["name"],
                lower=tuple(float(value) for value in item["lower"]),
                upper=tuple(float(value) for value in item["upper"]),
                units=tuple(item["units"]),
                source=item["source"],
                revision=item["revision"],
                status=item["status"],
            )
            for item in payload.get("limits", [])
        )
        return cls(
            sequence=int(payload["sequence"]),
            timestamp_ns=int(payload["timestamp_ns"]),
            clock_domain=str(payload["clock_domain"]),
            frame_id=str(payload["frame_id"]),
            names=tuple(payload["joint_names"]),
            positions=tuple(float(value) for value in payload["positions"]),
            velocities=tuple(float(value) for value in payload["velocities"]),
            units=tuple(payload["units"]),
            joint_types=tuple(payload["joint_types"]),
            signs=tuple(int(value) for value in payload["signs"]),
            zero_offsets=tuple(float(value) for value in payload["zero_offsets"]),
            limits=limits,
            calibration_id=str(payload["calibration_id"]),
            calibration_revision=str(payload["calibration_revision"]),
            model_id=str(payload["model_id"]),
            model_revision=str(payload["model_revision"]),
            source=str(payload["source"]),
            provenance=dict(payload["provenance"]),
            valid=bool(payload.get("valid", True)),
            raw_scales=tuple(float(value) for value in payload["raw_scales"]) if "raw_scales" in payload else None,
        )

    def limit_report(self) -> dict[str, Any]:
        return {
            layer.name: {
                "status": layer.status,
                "within": list(layer.contains(self.positions)),
                "source": layer.source,
                "revision": layer.revision,
            }
            for layer in self.limits
        }

    def canonical_from_raw(self, raw: Sequence[float]) -> tuple[float, ...]:
        """Apply scale, sign and SI offset. Without raw_scales, input is already SI."""
        if len(raw) != len(self.names):
            raise ContractError("raw vector length mismatch")
        return tuple(
            sign * float(value) * scale + offset
            for value, sign, offset, scale in zip(
                raw, self.signs, self.zero_offsets, self.raw_scales or (1.0,) * len(self.names)
            )
        )

    def raw_from_canonical(self, canonical: Sequence[float]) -> tuple[float, ...]:
        """Invert the declared affine map on its valid domain, without clipping."""
        if len(canonical) != len(self.names):
            raise ContractError("canonical vector length mismatch")
        return tuple(
            (float(value) - offset) / (sign * scale)
            for value, sign, offset, scale in zip(
                canonical, self.signs, self.zero_offsets, self.raw_scales or (1.0,) * len(self.names)
            )
        )


def from_positions(
    positions: Sequence[float],
    *,
    names: Sequence[str],
    units: Sequence[str],
    joint_types: Sequence[str],
    timestamp_ns: int = 0,
    clock_domain: str = "unspecified",
    frame_id: str = "base_link",
    sequence: int = 0,
    calibration_id: str = "unknown",
    calibration_revision: str = "unknown",
    model_id: str = "unknown",
    model_revision: str = "unknown",
    source: str = "unspecified",
    provenance: Mapping[str, Any] | None = None,
    limits: Sequence[JointLimitSet] = (),
    signs: Sequence[int] | None = None,
    zero_offsets: Sequence[float] | None = None,
    raw_scales: Sequence[float] | None = None,
) -> CanonicalJointState:
    count = len(positions)
    return CanonicalJointState(
        sequence=sequence,
        timestamp_ns=timestamp_ns,
        clock_domain=clock_domain,
        frame_id=frame_id,
        names=tuple(names),
        positions=tuple(float(value) for value in positions),
        velocities=tuple(0.0 for _ in range(count)),
        units=tuple(units),
        joint_types=tuple(joint_types),
        signs=tuple(signs or (1,) * count),
        zero_offsets=tuple(zero_offsets or (0.0,) * count),
        limits=tuple(limits),
        calibration_id=calibration_id,
        calibration_revision=calibration_revision,
        model_id=model_id,
        model_revision=model_revision,
        source=source,
        provenance=dict(provenance or {"source": source}),
        raw_scales=tuple(raw_scales) if raw_scales is not None else None,
    )
