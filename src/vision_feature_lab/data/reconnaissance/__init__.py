"""Dataset reconnaissance package for evaluating candidate discovery datasets."""

from vision_feature_lab.data.reconnaissance.analyzer import DatasetAnalyzer, ReconnaissanceProfile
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
