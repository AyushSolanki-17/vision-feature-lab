"""Dataset reconnaissance package for evaluating candidate discovery datasets.

This package provides analyzers, image inspection, statistical summaries,
subset selection, and reporting utilities used during Milestone 0 to evaluate
NABirds, Birdsnap, and the iNaturalist 2021 Aves candidate subset. It is the
foundation for Decision Record 0002 (discovery dataset selection).

Example:
    >>> from vision_feature_lab.data.reconnaissance import DatasetAnalyzer, run_reconnaissance
    >>> profiles = run_reconnaissance(dataset_name="compare", output_dir="reports/reconnaissance")

Attributes:
    DatasetAnalyzer: Computes :class:`ReconnaissanceProfile` from an adapter.
    ReconnaissanceProfile: Standardized multi-metric dataset profile.
    DistributionSummary: Statistical summary for a numeric distribution.
    compute_distribution_summary: Build a :class:`DistributionSummary`.
    inspect_image_file: Inspect a single image file for corruption/dimensions.
    inspect_image_directory: Batch inspection of a directory.
    parse_image_dimensions: Header-only image dimension parsing.
    ImageInspectionResult: Per-file inspection outcome.
    CandidateSubsetSelector: Deterministic subset filtering for large datasets.
    SubsetSpecification: Rules for subset construction.
    SubsetManifest: Reproducible manifest of selected subset.
    generate_markdown_report: Multi-dataset comparison report.
    generate_comparison_table_rows: Comparison rows for CSV export.
    export_reconnaissance_artifacts: Persist JSON/CSV/Markdown artifacts.
    run_reconnaissance: High-level orchestration entry point.
"""

from vision_feature_lab.data.reconnaissance.analyzer import (
    DatasetAnalyzer,
    ReconnaissanceProfile,
)
from vision_feature_lab.data.reconnaissance.image_inspector import (
    ImageInspectionResult,
    inspect_image_directory,
    inspect_image_file,
    parse_image_dimensions,
)
from vision_feature_lab.data.reconnaissance.reporting import (
    export_reconnaissance_artifacts,
    generate_comparison_table_rows,
    generate_markdown_report,
)
from vision_feature_lab.data.reconnaissance.runner import run_reconnaissance
from vision_feature_lab.data.reconnaissance.statistics import (
    DistributionSummary,
    compute_distribution_summary,
)
from vision_feature_lab.data.reconnaissance.subset import (
    CandidateSubsetSelector,
    SubsetManifest,
    SubsetSpecification,
)

__all__ = [
    "DatasetAnalyzer",
    "ReconnaissanceProfile",
    "DistributionSummary",
    "compute_distribution_summary",
    "inspect_image_file",
    "inspect_image_directory",
    "parse_image_dimensions",
    "ImageInspectionResult",
    "CandidateSubsetSelector",
    "SubsetSpecification",
    "SubsetManifest",
    "generate_markdown_report",
    "generate_comparison_table_rows",
    "export_reconnaissance_artifacts",
    "run_reconnaissance",
]
