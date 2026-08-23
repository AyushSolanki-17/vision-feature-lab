"""Vision Feature Lab package.

Top-level package for discovering and intervening on learned visual features
inside a frozen DINOv3 ViT-B/16 backbone using sparse autoencoders.

This package provides dataset adapters, representation inspection, activation
extraction, SAE training, feature analysis, evaluation, and intervention
utilities. It is the canonical source of implementation; Kaggle notebooks
install and import from this package rather than re-implementing logic.

Attributes:
    __version: Semantic version of the package following ``MAJOR.MINOR.PATCH``.
"""

__version__ = "0.1.0"
