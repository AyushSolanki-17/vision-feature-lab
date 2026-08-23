"""Vision backbone models and representation inspection for Vision Feature Lab.

This package is **Kaggle-only** for actual checkpoint execution. Local and CI
never download weights; ``load_dinov3`` raises ``RuntimeError`` outside Kaggle
to keep ``pytest``/``ci.yml`` fast and offline. Kagles uses the same package
from GitHub.

Example (Kaggle only):
    >>> from vision_feature_lab.models import load_dinov3  # doctest: +SKIP
    >>> model, info = load_dinov3(variant="vitb16")  # doctest: +SKIP
"""

from vision_feature_lab.models.loader import DINOv3LoadInfo, load_dinov3
from vision_feature_lab.models.representations import (
    RepresentationConfig,
    RepresentationProfile,
    RepresentationType,
    compare_representations,
    extract_representations,
    inspect_representations,
    representation_stats,
)

__all__ = [
    "load_dinov3",
    "DINOv3LoadInfo",
    "RepresentationConfig",
    "RepresentationType",
    "RepresentationProfile",
    "extract_representations",
    "inspect_representations",
    "compare_representations",
    "representation_stats",
]
