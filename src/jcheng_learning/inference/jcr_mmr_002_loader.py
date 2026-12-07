"""Load a JCR-MMR-002 16-D policy checkpoint behind the lerobot 0.7.1 extra.

This is the runtime half of ``inference.jcr_mmr_002_checkpoint``: the validator reads
the normalizer/config metadata without torch/lerobot, then this loader corrects
only the in-memory feature shapes and builds a ``lerobot.inference.PolicyRunner``.
The checkpoint files are never rewritten.

It is a port of B3 ``lerobot-jcr-mmr-002`` ``robots/jcr-mmr-002/checkpoint.py`` without the B3
``JCR_MMR_002_ACTION_FIELDS`` schema module. The module imports lerobot lazily inside
``load_jcr_mmr_002_policy_runner`` so base installs and CI never load torch.

The runner exposes the checkpoint's **raw action names** (for example
``teleop_arm.left_arm_joint_1``) in B3 semantic order ``L7, R7, LG, RG``, because
``PolicyRunner`` compares them verbatim with ``config.action_feature_names``.
Convert actions with ``ecosystem_to_b3`` (or pass ``B3_ACTION_FIELDS`` to
``action_chunk_from_canonical``) at the bridge boundary.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

from ..jcr_mmr_002_order import B3_ACTION_FIELDS, JCR_MMR_002_DIM, validate_b3_action_names
from .jcr_mmr_002_checkpoint import validate_jcr_mmr_002_checkpoint


def _lerobot_feature(spec_class: Any, feature: Any) -> Any:
    return spec_class(
        name=feature.name,
        shape=feature.shape,
        dtype=feature.dtype,
        kind=feature.kind,
        names=feature.names,
        semantics=feature.semantics,
    )


def load_jcr_mmr_002_policy_runner(
    checkpoint: str | Path,
    *,
    device: str = "cpu",
    camera_streams: Sequence[str] = (),
    image_size: tuple[int, int] = (224, 224),
    action_interval_s: float = 0.05,
    trust_remote_code: bool = False,
) -> tuple[Any, Any]:
    """Validate, load and build a ``PolicyRunner`` for a JCR-MMR-002 checkpoint.

    The normalizer dimensions and checkpoint action order are checked before any
    model is constructed. Requires the ``lerobot`` extra (lerobot 0.7.1).
    """
    if action_interval_s <= 0:
        raise ValueError("action_interval_s must be positive")
    report = validate_jcr_mmr_002_checkpoint(checkpoint)
    root = report.checkpoint

    from lerobot.inference import ExecutionMode, FeatureSpec, PolicyRunner
    from lerobot.policies import get_policy_class, make_pre_post_processors
    from lerobot.policies.pretrained import PreTrainedConfig

    from ..lerobot.jcr_mmr_002_policy import policy_features

    config = PreTrainedConfig.from_pretrained(root, trust_remote_code=trust_remote_code)
    input_features = getattr(config, "input_features", None)
    output_features = getattr(config, "output_features", None)
    if not isinstance(input_features, dict) or "observation.state" not in input_features:
        raise ValueError("checkpoint config has no observation.state input feature")
    if not isinstance(output_features, dict) or "action" not in output_features:
        raise ValueError("checkpoint config has no action output feature")
    if report.feature_shapes_need_correction:
        config.input_features["observation.state"] = replace(
            input_features["observation.state"], shape=(JCR_MMR_002_DIM,)
        )
        config.output_features["action"] = replace(
            output_features["action"], shape=(JCR_MMR_002_DIM,)
        )

    action_names = tuple(getattr(config, "action_feature_names", ()) or ())
    if action_names:
        validate_b3_action_names(action_names)
    else:
        action_names = report.action_names_b3

    config.pretrained_path = root
    config.device = device
    policy_class = get_policy_class(config.type)
    policy = policy_class.from_pretrained(root, config=config).to(device).eval()
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=config,
        pretrained_path=root,
        preprocessor_overrides={
            "device_processor": {"device": device},
            "rename_observations_processor": {"rename_map": {}},
        },
    )
    features, action_feature = policy_features(
        camera_streams,
        state_fields=B3_ACTION_FIELDS,
        action_fields=B3_ACTION_FIELDS,
        image_size=image_size,
    )
    features = tuple(_lerobot_feature(FeatureSpec, feature) for feature in features)
    action_feature = _lerobot_feature(FeatureSpec, action_feature)
    runner = PolicyRunner(
        policy,
        preprocessor,
        postprocessor,
        action_interval=action_interval_s,
        features=features,
        action_feature=replace(action_feature, names=action_names),
        modes=(ExecutionMode.CHUNK,),
    )
    return runner, config


__all__ = ["load_jcr_mmr_002_policy_runner"]
