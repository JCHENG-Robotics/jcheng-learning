"""π₀.₅ policy loading and prefix extraction (torch/lerobot are optional).

This package is the torch/lerobot side of the model boundary: it imports them
lazily, so ``import jcheng_learning`` and the ROS-free/torch-free inference core
keep working without them. The pure key-remap logic stays in
:mod:`jcheng_learning.inference.pi05_weights`, which this module consumes.

Scope: this is an offline representation extractor for research/rollout code —
it consumes recorded observations and returns hidden states. It commands no
motion, opens no device and holds no lease. Version note: the private attribute
names used below (``_preprocess_images``, ``embed_prefix``,
``_prepare_attention_masks_4d``, ``paligemma_with_expert.forward``) are lerobot
0.7.x internals; a lerobot bump must re-run the loader check in
``docs/m3/02-PI05-LOADER.md``.
"""

from __future__ import annotations

import os
from pathlib import Path

from ..inference.pi05_weights import assert_clean, compare_with_model, remap_vision_tower_keys


def load_pi05_policy(checkpoint: str | os.PathLike, device: str = "cuda"):
    """Load a π₀.₅ checkpoint with the vision tower repaired and verified.

    The checkpoint directory must contain ``model.safetensors``. The policy is
    first built by lerobot (``strict=False``), then the raw safetensors keys are
    remapped and loaded with ``strict=True``; any missing or unexpected key
    raises instead of leaving a randomly initialised submodule behind.
    """
    import torch
    from lerobot.policies.pi05 import PI05Policy
    from safetensors.torch import load_file

    from ..errors import DependencyError

    ckpt = Path(checkpoint)
    weights = ckpt / "model.safetensors"
    if not weights.is_file():
        raise FileNotFoundError(f"{weights} not found")

    try:
        policy = PI05Policy.from_pretrained(str(ckpt), strict=False)
    except Exception as exc:  # pragma: no cover - depends on lerobot version
        raise DependencyError(f"PI05Policy.from_pretrained failed: {exc}") from exc

    state_dict = remap_vision_tower_keys(load_file(str(weights)))
    report = compare_with_model(state_dict, policy.state_dict().keys())
    assert_clean(report)

    result = policy.load_state_dict(state_dict, strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(
            f"pi05 load mismatch: missing={len(result.missing_keys)} "
            f"unexpected={len(result.unexpected_keys)}"
        )

    policy = policy.to(device).eval()
    for parameter in policy.parameters():
        parameter.requires_grad_(False)
    return policy


class Pi05PrefixExtractor:
    """Turns raw observations into the π₀.₅ prefix hidden states ``z_{1:M}``.

    ``encode`` returns ``(prefix, pad)`` with ``prefix`` of shape ``(B, T, width)``
    and ``pad`` a boolean mask where ``True`` marks a valid token.
    """

    def __init__(self, checkpoint: str | os.PathLike, device: str = "cuda"):
        from lerobot.processor import PolicyProcessorPipeline

        self.device = device
        self.policy = load_pi05_policy(checkpoint, device)
        self.model = self.policy.model
        self.preprocessor = PolicyProcessorPipeline.from_pretrained(
            str(checkpoint), config_filename="policy_preprocessor.json"
        )

    @property
    def hidden_dim(self) -> int:
        config = getattr(self.model, "config", None)
        return int(config.width) if config is not None and hasattr(config, "width") else 2048

    def encode(self, raw: dict):
        """``raw`` must carry ``observation.images.top``/``left_wrist``/``right_wrist``
        as ``(B, 3, H, W)`` floats in ``[0, 1]``, ``observation.state`` as ``(B, 14)``
        and ``task`` as a list of strings — the layout the π₀.₅ preprocessor expects.
        """
        import torch
        from lerobot.policies.pi05.modeling_pi05 import make_att_2d_masks

        with torch.no_grad():
            batch = self.preprocessor(raw)
            images, image_masks = self.policy._preprocess_images(batch)
            tokens = batch["observation.language.tokens"]
            token_mask = batch["observation.language.attention_mask"]

            embeddings, pad, attention = self.model.embed_prefix(
                images, image_masks, tokens, token_mask
            )
            attention_4d = self.model._prepare_attention_masks_4d(
                make_att_2d_masks(pad, attention), dtype=torch.bfloat16
            )
            positions = torch.cumsum(pad, dim=1) - 1

            (out, _), _ = self.model.paligemma_with_expert.forward(
                attention_mask=attention_4d,
                position_ids=positions,
                past_key_values=None,
                inputs_embeds=[embeddings.to(torch.bfloat16), None],
                use_cache=False,
                adarms_cond=None,
            )
        return out, pad
