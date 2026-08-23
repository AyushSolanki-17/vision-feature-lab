"""Utility modules for Vision Feature Lab.

This package re-exports common I/O, logging, and reproducibility helpers
so that callers can import them from a single stable namespace.

Example:
    >>> from vision_feature_lab.utils import get_logger, ensure_dir, set_seed
    >>> logger = get_logger("my_experiment")
    >>> set_seed(42)

Attributes:
    setup_logging: Configure structured logging for the ``vision_feature_lab`` namespace.
    get_logger: Retrieve a namespaced child logger.
    load_yaml: Load YAML configuration.
    save_json: Persist JSON-serializable data.
    save_csv: Persist tabular data to CSV.
    save_text: Persist raw text.
    ensure_dir: Ensure filesystem directories exist.
    set_seed: Seed standard-library RNGs for reproducibility.
"""

from vision_feature_lab.utils.io import (
    ensure_dir,
    load_yaml,
    save_csv,
    save_json,
    save_text,
)
from vision_feature_lab.utils.logging import get_logger, setup_logging
from vision_feature_lab.utils.seeds import set_seed

__all__ = [
    "setup_logging",
    "get_logger",
    "load_yaml",
    "save_json",
    "save_csv",
    "save_text",
    "ensure_dir",
    "set_seed",
]
