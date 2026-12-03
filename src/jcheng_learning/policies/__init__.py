"""Model adapters: everything that needs torch/lerobot lives here, not in ``inference``.

The ROS-free inference core (``jcheng_learning.inference``) must stay importable in
an environment without torch or lerobot; ``tests/test_m3_inference_core.py``
enforces that by scanning its sources. Model loading and representation
extraction belong to this package instead.
"""

from .pi05 import Pi05PrefixExtractor, load_pi05_policy

__all__ = ["Pi05PrefixExtractor", "load_pi05_policy"]
