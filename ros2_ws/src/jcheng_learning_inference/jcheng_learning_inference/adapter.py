"""SmolVLA policy adapter for the Jazzy inference node.

torch and lerobot are imported lazily so the node module and its ROS tests can
load without the GPU stack. The pre/post processors are read from the
checkpoint, matching the formal training run.

The adapter's only contract with the node is ``action_dim``, ``chunk_size`` and
``predict_chunk(observation)``; a fake policy implements the same shape in the
tests.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


class SmolVLAAdapter:
    action_dim = 7
    chunk_size = 50

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        device: str = "cuda",
        task: str = "",
    ) -> None:
        import torch
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        self._torch = torch
        self._policy = (
            SmolVLAPolicy.from_pretrained(str(checkpoint)).to(device).eval()
        )
        self._preprocess, self._postprocess = make_pre_post_processors(
            self._policy.config,
            str(checkpoint),
            preprocessor_overrides={"device_processor": {"device": device}},
        )
        self._task = str(task)
        self.action_dim = int(getattr(self._policy.config, "action_dim", 7))
        self.chunk_size = int(self._policy.config.chunk_size)

    def predict_chunk(self, observation: Any):
        torch = self._torch
        sample = {
            "observation.images.camera1": _image_tensor(
                observation.images["top"], torch
            ),
            "observation.images.camera2": _image_tensor(
                observation.images["left_wrist"], torch
            ),
            "observation.state": torch.as_tensor(
                np.asarray(observation.state, dtype=np.float32),
                dtype=torch.float32,
            ),
            "task": self._task,
        }
        batch = self._preprocess(sample)
        with torch.inference_mode():
            prediction = self._postprocess(
                self._policy.predict_action_chunk(batch)
            )
        if prediction.ndim == 3:
            prediction = prediction[0]
        return prediction.detach().float().cpu().numpy()


def _image_tensor(image: Any, torch: Any):
    """Convert a PIL RGB frame to the CHW float [0, 1] layout used in training."""
    array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1)


__all__ = ["SmolVLAAdapter"]
