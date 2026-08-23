"""Deterministic seed utilities for reproducible experimentation."""

from __future__ import annotations

import os
import random
from typing import Optional


def set_seed(seed: int = 42) -> int:
    """Set seeds for standard random and hash seeds.

    Args:
        seed: Integer seed value.

    Returns:
        The seed value set.
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    return seed
