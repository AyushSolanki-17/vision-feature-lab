"""Data loading, adapters, and reconnaissance for Vision Feature Lab.

This package exposes dataset adapters for NABirds, Birdsnap, and
iNaturalist 2021 (Aves candidate subset), along with reconnaissance
utilities that produce standardized statistical profiles and reports.

Example:
    >>> from vision_feature_lab.data import NABirdsAdapter, DatasetAnalyzer
    >>> adapter = NABirdsAdapter()
    >>> analyzer = DatasetAnalyzer(adapter)
    >>> profile = analyzer.analyze(max_inspect_images=100)

Attributes:
    DatasetAdapter: Abstract base class for all dataset adapters.
    NABirdsAdapter: Adapter for the NABirds primary discovery dataset.
    BirdsnapAdapter: Adapter for Birdsnap cross-dataset validation.
    INaturalistAdapter: Adapter for iNaturalist 2021 candidate subsets.
"""

from vision_feature_lab.data.adapters import (
    AnnotationInventory,
    BirdsnapAdapter,
    ClassRecord,
    DatasetAdapter,
    ImageRecord,
    INaturalistAdapter,
    LicensingInfo,
    NABirdsAdapter,
    SplitInfo,
)
from vision_feature_lab.data.reconnaissance import (
    CandidateSubsetSelector,
    DatasetAnalyzer,
    DistributionSummary,
    ImageInspectionResult,
    ReconnaissanceProfile,
    SubsetManifest,
    SubsetSpecification,
    compute_distribution_summary,
    export_reconnaissance_artifacts,
    generate_comparison_table_rows,
    generate_markdown_report,
    inspect_image_directory,
    inspect_image_file,
    parse_image_dimensions,
    run_reconnaissance,
)

__all__ = [
    "DatasetAdapter",
    "ImageRecord",
    "ClassRecord",
    "SplitInfo",
    "AnnotationInventory",
    "LicensingInfo",
    "NABirdsAdapter",
    "BirdsnapAdapter",
    "INaturalistAdapter",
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
