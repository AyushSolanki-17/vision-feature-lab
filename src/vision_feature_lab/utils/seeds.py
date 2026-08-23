"""Deterministic seed utilities for reproducible experimentation.

This module seeds the Python standard library RNG and the process hash seed.
Additional frameworks (NumPy, PyTorch) should be seeded by their respective
modules when available; this helper covers the baseline reproducibility
requirements for dataset shuffling and file ordering.

Example:
    >>> from vision_feature_lab.utils.seeds import set_seed
    >>> set_seed(42)
    42
"""

from __future__ import annotations

import os
import random


def set_seed(seed: int = 42) -> int:
    """Set seeds for standard random and hash seeds.

    Sets :mod:`random` and the ``PYTHONHASHSEED`` environment variable so that
    hash randomization and random sampling are deterministic across runs.

    Args:
        seed: Integer seed value. Must be within ``0`` and ``2**32 - 1`` for
            full reproducibility across libraries.

    Returns:
        The seed value that was set, for convenient chaining or logging.

    Example:
        >>> set_seed(123)
        123
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    return seed
