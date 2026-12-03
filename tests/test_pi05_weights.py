"""Regression guard for the π₀.₅ vision-tower key repair.

The failure this pins down is silent: ``from_pretrained`` either raises into a
swallowed handler or loads a random vision tower. The test therefore asserts on
the *key sets*, not on any numeric output, so it needs neither torch nor weights.
"""

from __future__ import annotations

from jcheng_learning.inference.models import ARTIFACT_MISMATCH
from jcheng_learning.inference.pi05_weights import (
    VISION_SUFFIX,
    VISION_TOWER,
    LoadReport,
    assert_clean,
    compare_with_model,
    remap_vision_tower_keys,
)

PALIGEMMA = "model.paligemma_with_expert.paligemma.model"


def checkpoint_keys() -> dict[str, int]:
    """Keys as exported by the 5090 ``ema_final`` checkpoint."""
    return {
        f"{PALIGEMMA}.vision_tower.embeddings.patch_embedding.weight": 1,
        f"{PALIGEMMA}.vision_tower.encoder.layers.0.self_attn.q_proj.weight": 2,
        f"{PALIGEMMA}.vision_tower.post_layernorm.weight": 3,
        "model.paligemma_with_expert.gemma_expert.layers.0.mlp.down_proj.weight": 4,
        "model.action_in_proj.weight": 5,
    }


def model_keys() -> set[str]:
    """Keys the lerobot ``PI05Policy`` module exposes for the same checkpoint."""
    return {
        f"{PALIGEMMA}{VISION_TOWER}{VISION_SUFFIX}embeddings.patch_embedding.weight",
        f"{PALIGEMMA}{VISION_TOWER}{VISION_SUFFIX}encoder.layers.0.self_attn.q_proj.weight",
        f"{PALIGEMMA}{VISION_TOWER}{VISION_SUFFIX}post_layernorm.weight",
        "model.paligemma_with_expert.gemma_expert.layers.0.mlp.down_proj.weight",
        "model.action_in_proj.weight",
    }


def test_remap_targets_only_the_vision_tower() -> None:
    remapped = remap_vision_tower_keys(checkpoint_keys())
    assert set(remapped) == model_keys()
    # Non-vision keys are untouched.
    assert remapped["model.action_in_proj.weight"] == 5


def test_remap_is_idempotent() -> None:
    once = remap_vision_tower_keys(checkpoint_keys())
    twice = remap_vision_tower_keys(once)
    assert once == twice


def test_compare_reports_a_clean_load() -> None:
    report = compare_with_model(remap_vision_tower_keys(checkpoint_keys()), model_keys())
    assert report.is_clean
    assert report.total == 5
    assert report.remapped == 3
    assert "missing=0 unexpected=0" in report.summary()
    assert_clean(report)


def test_unrepaired_checkpoint_is_detected_not_swallowed() -> None:
    report = compare_with_model(checkpoint_keys(), model_keys())
    assert not report.is_clean
    assert len(report.missing) == 3
    assert len(report.unexpected) == 3
    assert report.remapped == 0


def test_assert_clean_raises_with_refusal_code() -> None:
    report = LoadReport(total=1, remapped=0, missing=("a",), unexpected=("b",))
    try:
        assert_clean(report)
    except ValueError as exc:
        assert ARTIFACT_MISMATCH in str(exc)
    else:  # pragma: no cover
        raise AssertionError("assert_clean accepted a dirty report")


def test_vision_prefix_constants_are_stable() -> None:
    # A lerobot bump that renames the tower must fail here, not in the field.
    assert VISION_TOWER == ".vision_tower."
    assert VISION_SUFFIX == "vision_model."
