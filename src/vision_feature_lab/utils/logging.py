"""Structured logging utilities."""

from __future__ import annotations

import logging
import sys
from typing import Any, Optional


class StructuredFormatter(logging.Formatter):
    """Formatter providing consistent timestamps and clean output."""

    DEFAULT_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

    def __init__(self, fmt: Optional[str] = None, datefmt: Optional[str] = None) -> None:
        super().__init__(fmt or self.DEFAULT_FORMAT, datefmt or self.DATE_FORMAT)


def setup_logging(
    level: str | int = logging.INFO,
    log_file: Optional[str] = None,
) -> logging.Logger:
    """Set up root and package logging configuration.

    Args:
        level: Logging level (e.g. "INFO", "DEBUG", logging.INFO).
        log_file: Optional path to output log file.

    Returns:
        Root logger for vision_feature_lab.
    """
    if isinstance(level, str):
        level_val = getattr(logging, level.upper(), logging.INFO)
    else:
        level_val = level

    logger = logging.getLogger("vision_feature_lab")
    logger.setLevel(level_val)

    # Avoid duplicate handlers
    if not logger.handlers:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level_val)
        console_handler.setFormatter(StructuredFormatter())
        logger.addHandler(console_handler)

        if log_file:
            file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
            file_handler.setLevel(level_val)
            file_handler.setFormatter(StructuredFormatter())
            logger.addHandler(file_handler)

    return logger


def get_logger(name: str) -> logging.Logger:
    """Get a named logger child of the vision_feature_lab namespace."""
    if not name.startswith("vision_feature_lab.") and name != "vision_feature_lab":
        name = f"vision_feature_lab.{name}"
    return logging.getLogger(name)
