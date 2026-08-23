"""I/O helpers for configurations, reports, and structured serialization.

This module centralizes filesystem interactions for YAML configs, JSON
artifacts, CSV tables, and Markdown reports. All write helpers ensure parent
directories exist and return resolved :class:`pathlib.Path` objects so callers
can chain artifact tracking.

Example:
    >>> from vision_feature_lab.utils.io import ensure_dir, save_json, load_yaml
    >>> cfg = load_yaml("configs/reconnaissance/nabirds.yaml")
    >>> out = ensure_dir("reports/reconnaissance")
    >>> save_json({"total": 48562}, out / "summary.json")
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import yaml


def ensure_dir(path: str | Path) -> Path:
    """Ensure parent or target directory exists.

    If ``path`` has a file suffix, its parent directory is created; otherwise
    the path itself is created as a directory.

    Args:
        path: Path to a directory or file whose parent should exist.

    Returns:
        Resolved :class:`pathlib.Path` object pointing to ``path``.

    Example:
        >>> ensure_dir("reports/reconnaissance")  # doctest: +SKIP
        >>> ensure_dir("reports/reconnaissance/report.json")  # doctest: +SKIP
    """
    p = Path(path).resolve()
    if p.suffix:  # It's a file path
        p.parent.mkdir(parents=True, exist_ok=True)
    else:
        p.mkdir(parents=True, exist_ok=True)
    return p


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load YAML configuration from file.

    Args:
        path: Path to a YAML file.

    Returns:
        Dictionary with configuration contents. Empty YAML yields an empty
        dict.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        yaml.YAMLError: If YAML parsing fails.

    Example:
        >>> cfg = load_yaml("configs/reconnaissance/comparative_recon.yaml")  # doctest: +SKIP
    """
    p = Path(path).resolve()
    if not p.exists():
        raise FileNotFoundError(f"Configuration file not found: {p}")
    with open(p, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data or {}


def save_yaml(data: dict[str, Any], path: str | Path) -> Path:
    """Save dictionary as formatted YAML.

    Args:
        data: Dictionary to serialize.
        path: Target file path (parent directories are created).

    Returns:
        Resolved :class:`pathlib.Path` of the saved file.

    Example:
        >>> save_yaml({"dataset": "nabirds"}, "outputs/config.yaml")  # doctest: +SKIP
    """
    p = ensure_dir(path)
    with open(p, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, indent=2)
    return p


def save_json(data: Any, path: str | Path, indent: int = 2) -> Path:
    """Save serializable data to JSON.

    Args:
        data: Data to serialize. Non-serializable values are coerced via
            ``str``.
        path: Target file path (parent directories are created).
        indent: Number of spaces for JSON indentation.

    Returns:
        Resolved :class:`pathlib.Path` of the saved file.

    Example:
        >>> save_json({"total_images": 48562}, "reports/summary.json")  # doctest: +SKIP
    """
    p = ensure_dir(path)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, default=str)
    return p


def load_json(path: str | Path) -> Any:
    """Load JSON from file.

    Args:
        path: Path to a JSON file.

    Returns:
        Parsed JSON content (dict, list, or primitive).

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        json.JSONDecodeError: If JSON parsing fails.

    Example:
        >>> data = load_json("reports/reconnaissance/reconnaissance_profiles.json")  # doctest: +SKIP
    """
    p = Path(path).resolve()
    if not p.exists():
        raise FileNotFoundError(f"JSON file not found: {p}")
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def save_csv(
    rows: list[dict[str, Any]],
    path: str | Path,
    fieldnames: list[str] | None = None,
) -> Path:
    """Save list of dictionaries as CSV.

    Args:
        rows: List of dict records where each dict represents a row.
        path: Target file path (parent directories are created).
        fieldnames: Optional explicit list/order of column headers. If
            ``None``, the keys of the first row are used.

    Returns:
        Resolved :class:`pathlib.Path` of the saved file.

    Example:
        >>> save_csv([{"dataset": "nabirds", "total": 48562}], "reports/table.csv")  # doctest: +SKIP
    """
    p = ensure_dir(path)
    if not rows:
        with open(p, "w", newline="", encoding="utf-8") as f:
            if fieldnames:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
        return p

    fields = fieldnames or list(rows[0].keys())
    with open(p, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            # Only write keys in fields
            filtered = {k: row.get(k, "") for k in fields}
            writer.writerow(filtered)
    return p


def save_text(text: str, path: str | Path) -> Path:
    """Save text content to file.

    Args:
        text: String content to write.
        path: Target file path (parent directories are created).

    Returns:
        Resolved :class:`pathlib.Path` of the saved file.

    Example:
        >>> save_text("# Report", "reports/reconnaissance/report.md")  # doctest: +SKIP
    """
    p = ensure_dir(path)
    with open(p, "w", encoding="utf-8") as f:
        f.write(text)
    return p
