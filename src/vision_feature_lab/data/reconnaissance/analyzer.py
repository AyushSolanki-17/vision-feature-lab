"""Dataset analyzer for generating standardized reconnaissance profiles.

This module defines :class:`ReconnaissanceProfile` — the consolidated,
JSON-serializable report for a single candidate dataset — and
:class:`DatasetAnalyzer`, which computes that profile from an adapter plus
optional local image inspection.

The analyzer is deliberately lightweight (no model inference) so that
Milestone 0 (dataset selection) can be completed without GPU or SAE code.

Example:
    >>> from vision_feature_lab.data.adapters.nabirds import NABirdsAdapter
    >>> from vision_feature_lab.data.reconnaissance.analyzer import DatasetAnalyzer
    >>> analyzer = DatasetAnalyzer(NABirdsAdapter())
    >>> profile = analyzer.analyze(max_inspect_images=200)
    >>> profile.total_images
    48562
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from vision_feature_lab.data.adapters.base import (
    AnnotationInventory,
    DatasetAdapter,
    LicensingInfo,
    SplitInfo,
)
from vision_feature_lab.data.reconnaissance.image_inspector import (
    inspect_image_directory,
)
from vision_feature_lab.data.reconnaissance.statistics import (
    DistributionSummary,
    compute_distribution_summary,
)
from vision_feature_lab.utils.logging import get_logger

logger = get_logger("data.reconnaissance.analyzer")


@dataclass
class ReconnaissanceProfile:
    """Standardized profile containing all reconnaissance metrics for a dataset.

    This is the primary output of :class:`DatasetAnalyzer` and the input to
    :mod:`vision_feature_lab.data.reconnaissance.reporting`.

    Attributes:
        dataset_name: Short dataset identifier (e.g. ``"nabirds"``).
        official_name: Full official title of the dataset.
        total_images: Total number of image records.
        num_classes: Total number of classes/species.
        images_per_class_stats: Distribution summary for per-class counts.
        splits: Mapping from split name to :class:`SplitInfo`.
        annotations_inventory: Inventory of available annotation types.
        licensing: Provenance, licensing, and pretraining overlap assessment.
        image_width_stats: Optional distribution summary for image widths.
        image_height_stats: Optional distribution summary for image heights.
        aspect_ratio_stats: Optional distribution summary for aspect ratios.
        inspected_image_count: Number of local image files inspected on disk.
        readable_image_count: Number of inspected files that were readable.
        corrupt_image_count: Number of inspected files that were corrupt.
        duplicate_image_count: Number of duplicates detected via MD5 hash.
        per_class_counts: Mapping from class_id to image count.
        execution_notes: Human-readable notes about execution decisions.
    """

    dataset_name: str
    official_name: str
    total_images: int
    num_classes: int
    images_per_class_stats: DistributionSummary
    splits: dict[str, SplitInfo]
    annotations_inventory: AnnotationInventory
    licensing: LicensingInfo
    image_width_stats: DistributionSummary | None = None
    image_height_stats: DistributionSummary | None = None
    aspect_ratio_stats: DistributionSummary | None = None
    inspected_image_count: int = 0
    readable_image_count: int = 0
    corrupt_image_count: int = 0
    duplicate_image_count: int = 0
    per_class_counts: dict[str, int] = field(default_factory=dict)
    execution_notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert entire profile to a JSON-serializable dictionary.

        All nested dataclasses and :class:`DistributionSummary` objects are
        recursively converted via :func:`dataclasses.asdict`.

        Returns:
            Dictionary suitable for JSON serialization.
        """
        return {
            "dataset_name": self.dataset_name,
            "official_name": self.official_name,
            "total_images": self.total_images,
            "num_classes": self.num_classes,
            "images_per_class_stats": self.images_per_class_stats.to_dict(),
            "splits": {k: asdict(v) for k, v in self.splits.items()},
            "annotations_inventory": asdict(self.annotations_inventory),
            "licensing": asdict(self.licensing),
            "image_width_stats": self.image_width_stats.to_dict()
            if self.image_width_stats
            else None,
            "image_height_stats": self.image_height_stats.to_dict()
            if self.image_height_stats
            else None,
            "aspect_ratio_stats": self.aspect_ratio_stats.to_dict()
            if self.aspect_ratio_stats
            else None,
            "inspected_image_count": self.inspected_image_count,
            "readable_image_count": self.readable_image_count,
            "corrupt_image_count": self.corrupt_image_count,
            "duplicate_image_count": self.duplicate_image_count,
            "per_class_counts": self.per_class_counts,
            "execution_notes": self.execution_notes,
        }


class DatasetAnalyzer:
    """Analyzes candidate datasets and computes statistical and metadata profiles.

    Wraps a :class:`vision_feature_lab.data.adapters.base.DatasetAdapter` and
    produces a :class:`ReconnaissanceProfile` by aggregating class
    distributions, split percentages, image dimensions, and optional local
    file-system inspection.

    Attributes:
        adapter: The dataset adapter providing metadata and records.
        local_image_dir: Optional path to a local directory of image files
            for header-based inspection. If ``None``, only metadata-derived
            metrics are computed.
    """

    def __init__(self, adapter: DatasetAdapter, local_image_dir: Path | str | None = None) -> None:
        """Initialize analyzer.

        Args:
            adapter: Dataset adapter instance to analyze.
            local_image_dir: Optional path to local image directory for
                corruption/dimension inspection. If the directory does not
                exist, no file inspection is performed.
        """
        self.adapter = adapter
        self.local_image_dir = Path(local_image_dir).resolve() if local_image_dir else None

    def analyze(self, max_inspect_images: int | None = 500) -> ReconnaissanceProfile:
        """Run full reconnaissance on the dataset.

        Loads adapter metadata, computes per-class distributions, aggregates
        image dimension statistics from metadata or local file inspection, and
        assembles a :class:`ReconnaissanceProfile`.

        Args:
            max_inspect_images: Maximum number of local image files to inspect
                when ``local_image_dir`` is set. ``None`` means no limit.

        Returns:
            :class:`ReconnaissanceProfile` containing complete metrics for
            reporting and decision making.

        Example:
            >>> from vision_feature_lab.data.adapters.birdsnap import BirdsnapAdapter
            >>> analyzer = DatasetAnalyzer(BirdsnapAdapter())
            >>> profile = analyzer.analyze(max_inspect_images=100)
            >>> profile.dataset_name
            'birdsnap'
        """
        logger.info(f"Starting reconnaissance analysis for dataset: {self.adapter.name}")
        notes: list[str] = []

        # 1. Load metadata
        self.adapter.load_metadata()
        images = self.adapter.get_images()
        classes = self.adapter.get_classes()
        splits = self.adapter.get_splits()
        inventory = self.adapter.get_annotations_inventory()
        licensing = self.adapter.get_licensing_and_provenance()

        # 2. Compute per-class distribution
        per_class: dict[str, int] = {}
        for c in classes:
            per_class[str(c.class_id)] = c.image_count

        if not per_class and images:
            for img in images:
                cid = str(img.class_id)
                per_class[cid] = per_class.get(cid, 0) + 1

        class_counts_list = list(per_class.values()) if per_class else [0]
        class_stats = compute_distribution_summary(class_counts_list)

        # 3. Image dimensions & aspect ratios from metadata (e.g. iNaturalist records)
        widths = [img.width for img in images if img.width is not None]
        heights = [img.height for img in images if img.height is not None]
        ratios = [
            round(img.width / img.height, 4)
            for img in images
            if img.width is not None and img.height is not None and img.height > 0
        ]

        width_stats = compute_distribution_summary(widths) if widths else None
        height_stats = compute_distribution_summary(heights) if heights else None
        aspect_ratio_stats = compute_distribution_summary(ratios) if ratios else None

        if widths:
            notes.append(
                f"Parsed image dimensions for {len(widths)} samples directly from metadata."
            )

        # 4. Local image inspection if files are present on disk
        inspected_count = 0
        readable_count = 0
        corrupt_count = 0
        dup_count = 0

        if self.local_image_dir and self.local_image_dir.exists():
            logger.info(f"Scanning local image directory: {self.local_image_dir}")
            insp_res = inspect_image_directory(self.local_image_dir, max_images=max_inspect_images)
            inspected_count = insp_res["total_inspected"]
            readable_count = insp_res["readable_count"]
            corrupt_count = insp_res["corrupt_count"]
            dup_count = insp_res["duplicate_count"]
            notes.append(
                f"Inspected {inspected_count} local images on disk: {readable_count} readable, {corrupt_count} corrupt, {dup_count} duplicate hashes."
            )

            # If metadata didn't have dimensions, compute from inspected local files
            if not widths and insp_res["results"]:
                local_w = [r.width for r in insp_res["results"] if r.width is not None]
                local_h = [r.height for r in insp_res["results"] if r.height is not None]
                local_r = [
                    r.aspect_ratio for r in insp_res["results"] if r.aspect_ratio is not None
                ]
                width_stats = compute_distribution_summary(local_w) if local_w else None
                height_stats = compute_distribution_summary(local_h) if local_h else None
                aspect_ratio_stats = compute_distribution_summary(local_r) if local_r else None
        else:
            notes.append(
                "No local image directory inspected; metrics computed from metadata and published specifications."
            )

        profile = ReconnaissanceProfile(
            dataset_name=self.adapter.name,
            official_name=licensing.official_name,
            total_images=len(images),
            num_classes=len(classes),
            images_per_class_stats=class_stats,
            splits=splits,
            annotations_inventory=inventory,
            licensing=licensing,
            image_width_stats=width_stats,
            image_height_stats=height_stats,
            aspect_ratio_stats=aspect_ratio_stats,
            inspected_image_count=inspected_count,
            readable_image_count=readable_count,
            corrupt_image_count=corrupt_count,
            duplicate_image_count=dup_count,
            per_class_counts=per_class,
            execution_notes=notes,
        )

        logger.info(
            f"Reconnaissance complete for {self.adapter.name}: {profile.total_images} images, {profile.num_classes} classes."
        )
        return profile
