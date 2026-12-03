"""π₀.₅ checkpoint key repair (vision tower) — pure functions, no torch import.

Why this module exists
----------------------
Some π₀.₅ checkpoints (the ``ema_final`` export produced on the 5090 box, and any
checkpoint derived from it) store the vision tower as::

    ...paligemma.model.vision_tower.embeddings.*
    ...paligemma.model.vision_tower.encoder.*

while the lerobot ``PI05Policy`` module expects::

    ...paligemma.model.vision_tower.vision_model.embeddings.*
    ...paligemma.model.vision_tower.vision_model.encoder.*

Loading such a checkpoint silently degrades:

- ``from_pretrained(strict=True)`` raises, and the caller that swallows the
  exception is left with a **randomly initialised policy**;
- ``from_pretrained(strict=False)`` loads the language model and the action
  expert correctly but leaves the **vision tower random** — the policy is blind.

Neither failure is visible in an action-error number alone, so the repair is an
explicit key remap followed by a strict verification of missing/unexpected keys.
The functions here are deliberately tensor-agnostic: a state dict is any mapping
from key to opaque value, so this module stays importable without torch/lerobot.

Provenance
----------
Derived from ``rlt/vla.py::remap_state_dict`` in the 5090 working tree
(``ums-5090:~/rjx/rlt_piper_x``, no git history). Renamed and re-expressed as a
pure function with a report so the failure is countable, not an exception that
can be swallowed. See ``docs/m3/02-PI05-LOADER.md``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from .models import ARTIFACT_MISMATCH

VISION_TOWER = ".vision_tower."
VISION_SUFFIX = "vision_model."
_INSERTED = VISION_TOWER + VISION_SUFFIX
_DOUBLED = _INSERTED + VISION_SUFFIX


def remap_vision_tower_keys(state_dict: Mapping[str, Any]) -> dict[str, Any]:
    """Insert ``vision_model.`` under ``.vision_tower.`` for every key.

    Idempotent: a key that already carries ``vision_tower.vision_model.`` is
    returned unchanged. Key order is preserved and values are passed through by
    reference (no copies, no dtype changes).
    """
    out: dict[str, Any] = {}
    for key, value in state_dict.items():
        new_key = key.replace(VISION_TOWER, _INSERTED)
        # Collapse the double insert so already-remapped input round-trips.
        new_key = new_key.replace(_DOUBLED, _INSERTED)
        out[new_key] = value
    return out


@dataclass(frozen=True)
class LoadReport:
    """Countable result of a strict load attempt."""

    total: int
    remapped: int
    missing: tuple[str, ...] = ()
    unexpected: tuple[str, ...] = ()

    @property
    def is_clean(self) -> bool:
        return not self.missing and not self.unexpected

    def summary(self) -> str:
        return (
            f"keys={self.total} remapped={self.remapped} "
            f"missing={len(self.missing)} unexpected={len(self.unexpected)}"
        )


def compare_with_model(
    state_dict: Mapping[str, Any],
    model_keys: Iterable[str],
) -> LoadReport:
    """Diff a (to-be-loaded) state dict against the model's own key set."""
    expected = set(model_keys)
    got = set(state_dict)
    remapped = sum(
        1 for key in got if VISION_TOWER + VISION_SUFFIX in key
    )
    return LoadReport(
        total=len(got),
        remapped=remapped,
        missing=tuple(sorted(expected - got)),
        unexpected=tuple(sorted(got - expected)),
    )


def assert_clean(report: LoadReport) -> None:
    """Raise on any missing/unexpected key.

    The message carries the stable refusal code ``ARTIFACT_MISMATCH`` so a
    runtime log can be traced back to the inference contract, plus a bounded
    sample of the offending keys.
    """
    if report.is_clean:
        return
    head = lambda keys: ", ".join(keys[:3])  # noqa: E731 - local formatting
    raise ValueError(
        f"{ARTIFACT_MISMATCH}: {report.summary()}; "
        f"missing[{head(report.missing)}] unexpected[{head(report.unexpected)}]"
    )
