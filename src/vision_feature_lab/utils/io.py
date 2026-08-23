"""I/O helpers for configurations, reports, and structured serialization."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import yaml


def ensure_dir(path: Union[str, Path]) -> Path:
    """Ensure parent or target directory exists.

    Args:
        path: Path to directory or file.

    Returns:
        Resolved Path object.
    """
    p = Path(path).resolve()
    if p.suffix:  # It's a file path
        p.parent.mkdir(parents=True, exist_ok=True)
    else:
        p.mkdir(parents=True, exist_ok=True)
    return p


def load_yaml(path: Union[str, Path]) -> Dict[str, Any]:
    """Load YAML configuration from file.

    Args:
        path: Path to YAML file.

    Returns:
        Dictionary with configuration.
    """
    p = Path(path).resolve()
    if not p.exists():
        raise FileNotFoundError(f"Configuration file not found: {p}")
    with open(p, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data or {}


def save_yaml(data: Dict[str, Any], path: Union[str, Path]) -> Path:
    """Save dictionary as formatted YAML.

    Args:
        data: Dictionary data.
        path: Target file path.

    Returns:
        Resolved Path of saved file.
    """
    p = ensure_dir(path)
    with open(p, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, indent=2)
    return p


def save_json(data: Any, path: Union[str, Path], indent: int = 2) -> Path:
    """Save serializable data to JSON.

    Args:
        data: Data to serialize.
        path: Target file path.
        indent: Indentation spaces.

    Returns:
        Resolved Path of saved file.
    """
    p = ensure_dir(path)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, default=str)
    return p


def load_json(path: Union[str, Path]) -> Any:
    """Load JSON from file.

    Args:
        path: Path to JSON file.

    Returns:
        Parsed JSON content.
    """
    p = Path(path).resolve()
    if not p.exists():
        raise FileNotFoundError(f"JSON file not found: {p}")
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def save_csv(rows: List[Dict[str, Any]], path: Union[str, Path], fieldnames: Optional[List[str]] = None) -> Path:
    """Save list of dictionaries as CSV.

    Args:
        rows: List of dict records.
        path: Target file path.
        fieldnames: Optional explicit list/order of column headers.

    Returns:
        Resolved Path of saved file.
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


def save_text(text: str, path: Union[str, Path]) -> Path:
    """Save text content to file.

    Args:
        text: String content.
        path: Target file path.

    Returns:
        Resolved Path of saved file.
    """
    p = ensure_dir(path)
    with open(p, "w", encoding="utf-8") as f:
        f.write(text)
    return p
