"""Reporting artifacts for DINOv3 representation reconnaissance (Phase 3).

Generates JSON, CSV, and Markdown artifacts analogous to the dataset
reconnaissance reporting, but specialized for representation shapes, statistics,
and the selection recommendation.

Example:
    >>> from vision_feature_lab.models.reporting import export_representation_artifacts  # doctest: +SKIP
    >>> arts = export_representation_artifacts(profiles, load_info, "reports/representation")  # doctest: +SKIP
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from vision_feature_lab.models.loader import DINOv3LoadInfo
from vision_feature_lab.models.representations import (
    RepresentationProfile,
    compare_representations,
)
from vision_feature_lab.utils.io import ensure_dir, save_csv, save_json, save_text
from vision_feature_lab.utils.logging import get_logger

logger = get_logger("models.reporting")


def generate_markdown_report(
    profiles: Sequence[RepresentationProfile],
    load_info: DINOv3LoadInfo,
    comparison: dict[str, Any],
) -> str:
    """Generate Markdown report for representation reconnaissance.

    Args:
        profiles: List of :class:`RepresentationProfile` objects.
        load_info: :class:`DINOv3LoadInfo` provenance record.
        comparison: Output of :func:`compare_representations`.

    Returns:
        Markdown report string.

    Example:
        >>> md = generate_markdown_report(profiles, info, comp)  # doctest: +SKIP
        >>> "Representation Reconnaissance" in md  # doctest: +SKIP
        True
    """
    lines: list[str] = []
    lines.append("# DINOv3 Representation Reconnaissance Report (Phase 3)")
    lines.append("")
    lines.append(
        "**Project:** Vision Feature Lab — Discovering and Intervening on Learned Visual Features"
    )
    lines.append("**Milestone:** Phase 3 (DINOv3 Representation Reconnaissance)")
    lines.append(
        f"**Model:** DINOv3 {load_info.variant} (weight_id: `{load_info.weight_id}`, dummy={load_info.is_dummy})"
    )
    lines.append(
        f"**Input resolution:** {load_info.input_resolution}×{load_info.input_resolution}, patch_size={load_info.patch_size}, embed_dim={load_info.embed_dim}"
    )
    lines.append(f"**Frozen:** {load_info.frozen}")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 1. Candidate Representations")
    lines.append("")
    lines.append("Per AGENTS.md §5.3, the following candidates were inspected:")
    lines.append("1. **CLS token** — global pooled token (1 per image)")
    lines.append(
        "2. **Patch tokens** — final-layer spatial tokens (196 per image @ 224px / 16px patches)"
    )
    lines.append("3. **Register/storage tokens** — 4 register tokens (per DINOv3 ViT-B/16 design)")
    lines.append(
        "4. **Intermediate layers** — patch tokens from transformer blocks (e.g. layers 3, 7, 11)"
    )
    lines.append("5. **All tokens** — concatenated sequence (optional, larger dimensionality)")
    lines.append("")
    lines.append("## 2. Comparative Metrics Matrix")
    lines.append("")
    lines.append(
        "| Representation | Shape (B=2) | Dtype | Mean | Std | Min | Max | NaN | Inf | Mean|Abs| |"
    )
    lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
    for row in comparison["comparison_rows"]:
        lines.append(
            f"| **{row['name']}** ({row['type']}) | {row['shape']} | {row['dtype']} | {row['mean']} | {row['std']} | {row['min']} | {row['max']} | {row['has_nan']} | {row['has_inf']} | {row['sparsity_mean_abs']} |"
        )
    lines.append("")
    lines.append("## 3. Per-Representation Shape Details")
    lines.append("")
    for p in profiles:
        lines.append(f"### {p.name}")
        lines.append(
            f"- Type: `{p.rep_type.value}`{f' (layer {p.layer})' if p.layer is not None else ''}"
        )
        lines.append(
            f"- Shape: `{p.shape}` (numel={p.numel}, per-sample={p.numel // max(1, p.shape[0]) if p.shape else 'n/a'})"
        )
        lines.append(f"- Dtype: `{p.dtype}` on `{p.device}`")
        lines.append(
            f"- Stats: mean={p.mean:.4f}, std={p.std:.4f}, min={p.min_val:.4f}, max={p.max_val:.4f}, mean_abs={p.sparsity_mean_abs:.4f}"
        )
        lines.append(f"- Health: has_nan={p.has_nan}, has_inf={p.has_inf}")
        lines.append("")
    lines.append("## 4. Recommendation for Experiment 001")
    lines.append("")
    rec = comparison["recommended"]
    if rec["name"]:
        lines.append(f"**Recommended representation:** `{rec['name']}`")
        lines.append(f"- Rationale: {rec['rationale']}")
        if rec.get("layer") is not None:
            lines.append(f"- Layer: {rec['layer']}")
        lines.append("")
        lines.append(
            "> This recommendation is the input to Decision Record `0003-representation-selection.md` and must be finalized via a documented experiment before SAE training."
        )
    else:
        lines.append(f"**No recommendation:** {rec['rationale']}")
    lines.append("")
    lines.append("## 5. Selection Constraints for Experiment 001")
    lines.append("")
    lines.append("- Backbone remains **frozen** (AGENTS.md §5.1).")
    lines.append(
        "- Exact representation (`type`, `layer`, `normalization`) must be stored in configuration before SAE training (AGENTS.md §5.3)."
    )
    lines.append(
        "- Do not hard-code a layer throughout the codebase; use :class:`RepresentationConfig`."
    )
    lines.append(
        "- Intervention and evaluation stages must reference the selected representation identifier for provenance."
    )
    return "\n".join(lines)


def export_representation_artifacts(
    profiles: Sequence[RepresentationProfile],
    load_info: DINOv3LoadInfo,
    output_dir: Path | str,
) -> dict[str, Path]:
    """Export JSON profiles, comparison CSV, and Markdown report.

    Args:
        profiles: Sequence of :class:`RepresentationProfile` objects.
        load_info: :class:`DINOv3LoadInfo` provenance record.
        output_dir: Output directory (created if needed).

    Returns:
        Dict mapping artifact keys (``json_profiles``, ``csv_comparison``,
        ``markdown_report``, ``provenance_json``) to written paths.

    Example:
        >>> arts = export_representation_artifacts(profiles, info, "reports/representation")  # doctest: +SKIP
        >>> "markdown_report" in arts  # doctest: +SKIP
        True
    """
    out = ensure_dir(output_dir)
    comparison = compare_representations(profiles)

    # JSON profiles
    json_path = out / "representation_profiles.json"
    save_json([p.to_dict() for p in profiles], json_path)

    # Comparison CSV
    csv_path = out / "representation_comparison.csv"
    save_csv(comparison["comparison_rows"], csv_path)

    # Provenance JSON
    provenance_path = out / "dinov3_load_info.json"
    save_json(load_info.to_dict(), provenance_path)
    # Also save combined comparison JSON
    combined_path = out / "representation_selection.json"
    save_json(comparison, combined_path)

    # Markdown
    md_path = out / "representation_reconnaissance_report.md"
    md_content = generate_markdown_report(profiles, load_info, comparison)
    save_text(md_content, md_path)

    logger.info(f"Exported representation artifacts to {out}")
    return {
        "json_profiles": json_path,
        "csv_comparison": csv_path,
        "markdown_report": md_path,
        "provenance_json": provenance_path,
        "selection_json": combined_path,
    }
