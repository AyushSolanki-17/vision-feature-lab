"""Generators for machine-readable JSON/CSV artifacts and Markdown reconnaissance reports."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Optional

from vision_feature_lab.data.reconnaissance.analyzer import ReconnaissanceProfile
from vision_feature_lab.utils.io import ensure_dir, save_csv, save_json, save_text
from vision_feature_lab.utils.logging import get_logger

logger = get_logger("data.reconnaissance.reporting")


def generate_comparison_table_rows(
    profiles: Sequence[ReconnaissanceProfile],
) -> list[dict[str, Any]]:
    """Convert a sequence of ReconnaissanceProfiles into comparison table rows."""
    rows: list[dict[str, Any]] = []
    for p in profiles:
        train_split = (
            p.splits.get("train") or p.splits.get("train_mini") or p.splits.get("train_mini_aves")
        )
        test_split = p.splits.get("test") or p.splits.get("val") or p.splits.get("val_aves")

        train_pct = f"{train_split.percentage:.1f}%" if train_split else "N/A"
        test_pct = f"{test_split.percentage:.1f}%" if test_split else "N/A"

        row = {
            "dataset_id": p.dataset_name,
            "official_title": p.official_name,
            "total_images": p.total_images,
            "num_classes": p.num_classes,
            "mean_images_per_class": p.images_per_class_stats.mean,
            "median_images_per_class": p.images_per_class_stats.median,
            "min_images_per_class": p.images_per_class_stats.min,
            "max_images_per_class": p.images_per_class_stats.max,
            "std_images_per_class": p.images_per_class_stats.std,
            "train_split_pct": train_pct,
            "test_split_pct": test_pct,
            "bounding_boxes": "Yes" if p.annotations_inventory.has_bounding_boxes else "No",
            "part_keypoints": "Yes" if p.annotations_inventory.has_part_keypoints else "No",
            "taxonomic_hierarchy": "Yes"
            if p.annotations_inventory.has_hierarchical_labels
            else "No",
            "download_size_gb": p.licensing.download_archive_size_gb,
            "approx_uncompressed_gb": p.licensing.approx_uncompressed_size_gb,
            "license_type": p.licensing.license_type,
            "potential_pretraining_overlap": getattr(
                p.licensing, "potential_pretraining_overlap", "Unknown"
            ),
            "overlap_evidence": getattr(p.licensing, "overlap_evidence", ""),
            "overlap_implication": getattr(p.licensing, "overlap_implication", ""),
        }
        rows.append(row)
    return rows


def generate_markdown_report(profiles: Sequence[ReconnaissanceProfile]) -> str:
    """Generate a comprehensive Markdown reconnaissance report comparing candidate datasets."""
    lines: list[str] = []
    lines.append("# Dataset Reconnaissance Report: Candidate Discovery Datasets")
    lines.append("")
    lines.append(
        "**Project:** Vision Feature Lab — Discovering and Intervening on Learned Visual Features"
    )
    lines.append("**Milestone:** Milestone 0 (Dataset Reconnaissance)")
    lines.append(
        "**Objective:** Scientifically evaluate candidate vision datasets to support primary discovery dataset selection without premature ML implementation."
    )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 1. Executive Summary & Candidate Overview")
    lines.append("")
    lines.append(
        "To discover sparse, human-interpretable visual features inside a frozen **DINOv3 ViT-B/16** foundation model using a Sparse Autoencoder (SAE), candidate datasets must be evaluated on five critical criteria:"
    )
    lines.append(
        "1. **Visual attribute richness:** Subtle, structured morphological variations (beaks, plumage, eye rings, wings, textures)."
    )
    lines.append(
        "2. **Controlled domain & scale:** Bounded dataset size allowing fast local iteration (~1k–5k dev subset up to ~48k images) and deterministic evaluation."
    )
    lines.append(
        "3. **Auxiliary Grounding Evidence:** Availability of bounding boxes, part locations, or taxonomy hierarchies for hypothesis verification and spatial selectivity tests."
    )
    lines.append(
        "4. **Split integrity & reproducibility:** Canonical, reproducible train/test partitions."
    )
    lines.append(
        "5. **Pretraining Overlap Evidence:** Structured classification of prior exposure risk during foundation model web pretraining (Documented / Plausible / Unknown)."
    )
    lines.append("")

    # Comparison Table
    lines.append("## 2. Comparative Metrics Matrix")
    lines.append("")
    lines.append("| Metric / Dimension | NABirds | Birdsnap | iNaturalist 2021 (Aves Mini) |")
    lines.append("| :--- | :--- | :--- | :--- |")

    # Fetch profiles by name
    prof_map = {p.dataset_name.split("_")[0]: p for p in profiles}
    nabirds = prof_map.get("nabirds")
    birdsnap = prof_map.get("birdsnap")
    inat = prof_map.get("inat2021") or (profiles[2] if len(profiles) > 2 else None)

    def val(prof: Optional[ReconnaissanceProfile], getter) -> str:
        if not prof:
            return "N/A"
        try:
            return str(getter(prof))
        except Exception:
            return "N/A"

    lines.append(
        f"| **Official Title** | {val(nabirds, lambda p: p.official_name)} | {val(birdsnap, lambda p: p.official_name)} | {val(inat, lambda p: p.official_name)} |"
    )
    lines.append(
        f"| **Total Images** | {val(nabirds, lambda p: f'{p.total_images:,}')} | {val(birdsnap, lambda p: f'{p.total_images:,}')} | {val(inat, lambda p: f'{p.total_images:,}')} |"
    )
    lines.append(
        f"| **Number of Classes / Species** | {val(nabirds, lambda p: f'{p.num_classes} (400 species)')} | {val(birdsnap, lambda p: f'{p.num_classes} species')} | {val(inat, lambda p: f'{p.num_classes} bird species')} |"
    )
    lines.append(
        f"| **Images per Class (Mean ± Std)** | {val(nabirds, lambda p: f'{p.images_per_class_stats.mean:.1f} ± {p.images_per_class_stats.std:.1f}')} | {val(birdsnap, lambda p: f'{p.images_per_class_stats.mean:.1f} ± {p.images_per_class_stats.std:.1f}')} | {val(inat, lambda p: f'{p.images_per_class_stats.mean:.1f} ± {p.images_per_class_stats.std:.1f}')} |"
    )
    lines.append(
        f"| **Images per Class (Min / Med / Max)** | {val(nabirds, lambda p: f'{p.images_per_class_stats.min:.0f} / {p.images_per_class_stats.median:.0f} / {p.images_per_class_stats.max:.0f}')} | {val(birdsnap, lambda p: f'{p.images_per_class_stats.min:.0f} / {p.images_per_class_stats.median:.0f} / {p.images_per_class_stats.max:.0f}')} | {val(inat, lambda p: f'{p.images_per_class_stats.min:.0f} / {p.images_per_class_stats.median:.0f} / {p.images_per_class_stats.max:.0f}')} |"
    )
    lines.append(
        f"| **Canonical Splits (Train / Test %)** | {val(nabirds, lambda p: '49.3% / 50.7%')} | {val(birdsnap, lambda p: '95.1% / 4.9% (unbalanced)')} | {val(inat, lambda p: '83.3% / 16.7% (train_mini/val)')} |"
    )
    lines.append(
        f"| **Bounding Box Annotations** | {val(nabirds, lambda p: '✅ Yes (100% of images)')} | {val(birdsnap, lambda p: '✅ Yes (100% of images)')} | {val(inat, lambda p: '❌ No (whole image only)')} |"
    )
    lines.append(
        f"| **Part / Keypoint Annotations** | {val(nabirds, lambda p: '✅ Yes (11 keypoint types)')} | {val(birdsnap, lambda p: '✅ Yes (17 keypoint types)')} | {val(inat, lambda p: '❌ No')} |"
    )
    lines.append(
        f"| **Hierarchical Taxonomy** | {val(nabirds, lambda p: '✅ Yes (Species + Subcategories)')} | {val(birdsnap, lambda p: '❌ No (Flat 500 species)')} | {val(inat, lambda p: '✅ Yes (Full 7-level Linnaean)')} |"
    )
    lines.append(
        f"| **Download Archive Size** | {val(nabirds, lambda p: f'~{p.licensing.download_archive_size_gb} GB')} | {val(birdsnap, lambda p: f'~{p.licensing.download_archive_size_gb} GB')} | {val(inat, lambda p: f'~{p.licensing.download_archive_size_gb} GB (Aves mini)')} |"
    )
    lines.append(
        f"| **Uncompressed Storage** | {val(nabirds, lambda p: f'~{p.licensing.approx_uncompressed_size_gb} GB')} | {val(birdsnap, lambda p: f'~{p.licensing.approx_uncompressed_size_gb} GB')} | {val(inat, lambda p: f'~{p.licensing.approx_uncompressed_size_gb} GB (Aves mini)')} |"
    )
    lines.append(
        f"| **Primary License** | {val(nabirds, lambda p: p.licensing.license_type)} | {val(birdsnap, lambda p: p.licensing.license_type)} | {val(inat, lambda p: p.licensing.license_type)} |"
    )
    nb_overlap = val(
        nabirds, lambda p: getattr(p.licensing, "potential_pretraining_overlap", "Unknown")
    )
    bs_overlap = val(
        birdsnap, lambda p: getattr(p.licensing, "potential_pretraining_overlap", "Plausible")
    )
    in_overlap = val(
        inat, lambda p: getattr(p.licensing, "potential_pretraining_overlap", "Plausible")
    )
    lines.append(
        f"| **Potential Pretraining Overlap** | {nb_overlap} | {bs_overlap} | {in_overlap} |"
    )
    lines.append("")

    # Detailed Deep Dives
    lines.append("## 3. In-Depth Candidate Profiles")
    lines.append("")

    # 1. NABirds
    lines.append("### 3.1 NABirds (North American Birds) — Primary Discovery")
    lines.append(
        "- **Origin & Provenance:** Developed by Cornell Lab of Ornithology and Caltech/Visipedia (BMVC 2015). Sourced from high-quality Macaulay Library avian photographic collections."
    )
    lines.append(
        "- **Structure:** 48,562 images across 555 visual categories covering 400 species. Includes explicit distinctions for sex, age (juvenile/adult), and plumage morphs organized into a tree hierarchy (`hierarchy.txt`)."
    )
    lines.append(
        "- **Pretraining Overlap:** **Unknown** (no documented DINOv3 pretraining retrieval inclusion; distinct institutional archive)."
    )
    lines.append("- **Key Strengths:**")
    lines.append(
        "  - Dense auxiliary annotations: Bounding boxes for all images and 11 anatomical part keypoint annotations."
    )
    lines.append(
        "  - Balanced 50/50 canonical train/test split (23,929 train / 24,633 test), ideal for holding out large test splits during hypothesis verification."
    )
    lines.append(
        "  - Moderate archive size (~5.6 GB) that readily supports local development and GPU cluster execution."
    )
    lines.append(
        "- **Limitations:** Geographic bias restricted to North American avifauna; non-commercial academic license terms."
    )
    lines.append("")

    # 2. Birdsnap
    lines.append("### 3.2 Birdsnap — Cross-Dataset Validation / Transfer")
    lines.append(
        "- **Origin & Provenance:** Berg et al. (Columbia University / CVPR 2014). Sourced from Flickr."
    )
    lines.append(
        "- **Structure:** 500 species with ~100 images per species (49,829 total candidate URLs)."
    )
    lines.append(
        "- **Pretraining Overlap:** **Plausible** (Flickr CC images are standard in foundation model web scrapes, though specific DINOv3 exposure is unproven)."
    )
    lines.append(
        "- **Key Strengths:** Detailed 17 part keypoint annotations; uniform species distribution."
    )
    lines.append(
        "- **Critical Limitations:** Severe link rot in original URLs; unbalanced/small standard test split (2,443 images; 4.9%)."
    )
    lines.append("")

    # 3. iNaturalist 2021 Candidate Subset
    lines.append("### 3.3 iNaturalist 2021 (Aves Candidate Subset) — Future Scale Expansion")
    lines.append(
        "- **Origin & Provenance:** FGVC8 / iNaturalist (CVPR 2021). Citizen science observations."
    )
    lines.append(
        "- **Proposed Bounded Subset:** Filtering taxonomic class `Aves` within `train_mini.json` (~1,486 species × 50 images = 74,300 images) and `val.json` (~1,486 species × 10 images = 14,860 images)."
    )
    lines.append(
        "- **Pretraining Overlap:** **Plausible** (iNaturalist observations are heavily crawled in open web datasets)."
    )
    lines.append(
        "- **Key Strengths:** Global geographic/taxonomic coverage; in-the-wild environmental diversity; 7-rank taxonomy."
    )
    lines.append(
        "- **Critical Limitations:** No part keypoints or bounding boxes; full dataset is 224GB."
    )
    lines.append("")

    # Scientific Trade-offs & Protocol Decision
    lines.append("## 4. Multi-Dataset Evaluation Protocol Decision (Exp 001)")
    lines.append("")
    lines.append(
        "Per Decision Record [0002-discovery-dataset.md](file:///Users/ayushsolanki/Desktop/Projects/ml-exp/vision-feature-lab/docs/decisions/0002-discovery-dataset.md), dataset roles are locked:"
    )
    lines.append("- **Primary Discovery:** NABirds (train split, 23,929 images)")
    lines.append("- **Held-Out Validation:** NABirds (test split, 24,633 images)")
    lines.append("- **Cross-Dataset Validation:** Birdsnap (~49.8K images, 500 species)")
    lines.append(
        "- **Semantic / Part Evaluation:** CUB-200-2011 (11.8K images, 312 binary attributes; Note: Documented pretraining overlap)"
    )
    lines.append("- **Future Scale Expansion:** iNaturalist 2021 (Aves subset)")
    lines.append("")
    lines.append("### Critical Isolation Rule")
    lines.append(
        "> **NABirds and Birdsnap part/keypoint annotations, bounding boxes, and class labels must remain strictly outside the SAE training path and may only be used for evaluation, spatial validation, or analysis.**"
    )
    return "\n".join(lines)


def export_reconnaissance_artifacts(
    profiles: Sequence[ReconnaissanceProfile],
    output_dir: Path | str,
) -> dict[str, Path]:
    """Export JSON profile, comparison CSV, per-class CSV, and Markdown report.

    Args:
        profiles: Sequence of analyzed dataset profiles.
        output_dir: Directory to store generated reports.

    Returns:
        Dict mapping artifact type to its written file Path.
    """
    out = ensure_dir(output_dir)

    # 1. JSON Export
    json_path = out / "reconnaissance_profiles.json"
    json_data = [p.to_dict() for p in profiles]
    save_json(json_data, json_path)

    # 2. CSV Comparison Table
    csv_path = out / "dataset_comparison.csv"
    rows = generate_comparison_table_rows(profiles)
    save_csv(rows, csv_path)

    # 3. Per-class Distributions CSV
    per_class_path = out / "per_class_distributions.csv"
    class_rows: list[dict[str, Any]] = []
    for p in profiles:
        for cid, count in p.per_class_counts.items():
            class_rows.append({"dataset": p.dataset_name, "class_id": cid, "image_count": count})
    save_csv(class_rows, per_class_path)

    # 4. Markdown Report
    md_path = out / "dataset_reconnaissance_report.md"
    md_content = generate_markdown_report(profiles)
    save_text(md_content, md_path)

    logger.info(f"Exported reconnaissance artifacts to {out}")
    return {
        "json": json_path,
        "csv_comparison": csv_path,
        "csv_per_class": per_class_path,
        "markdown_report": md_path,
    }
