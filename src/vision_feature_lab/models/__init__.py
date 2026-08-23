"""Vision backbone models and representation inspection for Vision Feature Lab.

This package provides the DINOv3 ViT-B/16 loader, representation extraction
utilities (CLS, patch, register tokens, intermediate layers), and diagnostic
profiling for Milestone 3 (Representation Reconnaissance). The backbone is kept
frozen for Experiment 001; SAE training never backpropagates into it.

Example:
    >>> from vision_feature_lab.models import load_dinov3, inspect_representations  # doctest: +SKIP
    >>> model, info = load_dinov3(variant="vitb16", weights="facebook/dinov3-vits16")  # doctest: +SKIP
    >>> profiles = inspect_representations(model, dummy_batch)  # doctest: +SKIP
"""

from vision_feature_lab.models.loader import DINOv3LoadInfo, DummyDINOv3, load_dinov3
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
    "DummyDINOv3",
    "RepresentationConfig",
    "RepresentationType",
    "RepresentationProfile",
    "extract_representations",
    "inspect_representations",
    "compare_representations",
    "representation_stats",
]
