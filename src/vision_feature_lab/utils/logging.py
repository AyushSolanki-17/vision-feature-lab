"""Structured logging utilities for Vision Feature Lab.

This module provides a consistent logging configuration used across data
ingestion, model loading, activation extraction, SAE training, and evaluation
stages. It ensures timestamps, levels, and namespaced names are uniform and
that log duplication is avoided when :func:`setup_logging` is called multiple
times.

Example:
    >>> from vision_feature_lab.utils.logging import setup_logging, get_logger
    >>> setup_logging(level="INFO")
    >>> logger = get_logger("data.adapters.nabirds")
    >>> logger.info("Loaded metadata")
"""

from __future__ import annotations

import logging
import sys


class StructuredFormatter(logging.Formatter):
    """Formatter providing consistent timestamps and clean output.

    Uses a fixed timestamp format and a single-line layout that includes the
    log level, logger name, and message. Suitable for both console and file
    handlers.

    Attributes:
        DEFAULT_FORMAT: Default log line format string.
        DATE_FORMAT: Default date formatting string.
    """

    DEFAULT_FORMAT: str = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    DATE_FORMAT: str = "%Y-%m-%d %H:%M:%S"

    def __init__(self, fmt: str | None = None, datefmt: str | None = None) -> None:
        """Initialize the formatter.

        Args:
            fmt: Log format string. Defaults to :attr:`DEFAULT_FORMAT`.
            datefmt: Date format string. Defaults to :attr:`DATE_FORMAT`.
        """
        super().__init__(fmt or self.DEFAULT_FORMAT, datefmt or self.DATE_FORMAT)


def setup_logging(
    level: str | int = logging.INFO,
    log_file: str | None = None,
) -> logging.Logger:
    """Set up root and package logging configuration.

    Configures the ``vision_feature_lab`` namespace logger with a stream
    handler (stdout) and an optional file handler. Re-invoking this function
    does not add duplicate handlers.

    Args:
        level: Logging level as string (e.g. ``"INFO"``, ``"DEBUG"``) or
            integer constant (e.g. ``logging.INFO``).
        log_file: Optional path to a file where logs should also be appended.
            If ``None``, only the console handler is configured.

    Returns:
        The configured ``vision_feature_lab`` logger instance.

    Example:
        >>> setup_logging(level="DEBUG", log_file="outputs/run.log")
    """
    if isinstance(level, str):
        level_val = getattr(logging, level.upper(), logging.INFO)
    else:
        level_val = level

    logger = logging.getLogger("vision_feature_lab")
    logger.setLevel(level_val)

    # Avoid duplicate handlers on repeated calls.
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
    """Get a named logger child of the ``vision_feature_lab`` namespace.

    Ensures that short names are automatically prefixed with
    ``vision_feature_lab.`` so that hierarchy and filtering remain
    consistent.

    Args:
        name: Logger name, either fully qualified (e.g.
            ``"vision_feature_lab.data.adapters"``) or short (e.g.
            ``"data.adapters"``).

    Returns:
        Configured :class:`logging.Logger` instance.

    Example:
        >>> logger = get_logger("models.dinov3")
        >>> logger.warning("Falling back to curated reference")
    """
    if not name.startswith("vision_feature_lab.") and name != "vision_feature_lab":
        name = f"vision_feature_lab.{name}"
    return logging.getLogger(name)
