"""Base data models and abstract adapter contract for candidate datasets.

This module defines the canonical in-memory representations for dataset
records and the abstract interface that all concrete adapters must implement.
It isolates the rest of the pipeline (reconnaissance, activation extraction,
SAE training) from dataset-specific file formats and parsing quirks.

Example:
    >>> from vision_feature_lab.data.adapters.base import DatasetAdapter
    >>> class MyAdapter(DatasetAdapter):  # doctest: +SKIP
    ...     @property
    ...     def name(self): return "mydata"
    ...     def load_metadata(self): ...
    ...     def get_images(self): ...
    ...     def get_classes(self): ...
    ...     def get_splits(self): ...
    ...     def get_annotations_inventory(self): ...
    ...     def get_licensing_and_provenance(self): ...
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ImageRecord:
    """Standardized representation of a single dataset sample.

    Attributes:
        image_id: Unique identifier for the image within the dataset.
        file_name: Relative or absolute path/filename for the image.
        class_id: Identifier of the semantic class/species this image belongs to.
        class_name: Human-readable class name, if available.
        split: Dataset split assignment (e.g. ``"train"``, ``"val"``, ``"test"``).
        width: Image width in pixels, if known from metadata or inspection.
        height: Image height in pixels, if known.
        bounding_box: Optional ``(x, y, w, h)`` bounding box in pixel coordinates.
        part_annotations: Optional dictionary of part/keypoint annotations.
        license: License identifier string for this image, if applicable.
        extra_metadata: Free-form dictionary for dataset-specific fields
            (e.g. photographer, URL, timestamp, geolocation).
    """

    image_id: str
    file_name: str
    class_id: str | int
    class_name: str | None = None
    split: str | None = None  # e.g., 'train', 'val', 'test'
    width: int | None = None
    height: int | None = None
    bounding_box: tuple[float, float, float, float] | None = None
    part_annotations: dict[str, Any] | None = None
    license: str | None = None
    extra_metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ClassRecord:
    """Taxonomic or semantic class definition.

    Attributes:
        class_id: Unique class identifier.
        class_name: Human-readable class name (common name, display name).
        scientific_name: Binomial scientific name, if available.
        taxonomy_parent_id: Identifier of parent in taxonomic hierarchy.
        taxonomic_hierarchy: Mapping of rank to value (e.g. ``{"family": "Paridae"}``).
        image_count: Number of images belonging to this class.
    """

    class_id: str | int
    class_name: str
    scientific_name: str | None = None
    taxonomy_parent_id: str | int | None = None
    taxonomic_hierarchy: dict[str, str] = field(default_factory=dict)
    image_count: int = 0


@dataclass
class SplitInfo:
    """Dataset partition summary.

    Attributes:
        name: Split name (e.g. ``"train"``, ``"test"``, ``"train_mini_aves"``).
        image_count: Number of images in this split.
        class_count: Number of distinct classes/species in this split.
        percentage: Percentage of total dataset images belonging to this split.
    """

    name: str
    image_count: int
    class_count: int
    percentage: float = 0.0


@dataclass
class AnnotationInventory:
    """Inventory of available labels and auxiliary annotations.

    Attributes:
        has_bounding_boxes: Whether bounding box annotations are available.
        has_part_keypoints: Whether part/keypoint annotations are available.
        has_hierarchical_labels: Whether hierarchical/taxonomic labels exist.
        has_splits: Whether canonical train/test splits are defined.
        has_geolocation: Whether geolocation metadata is available.
        has_timestamps: Whether capture timestamps are available.
        has_photographer_metadata: Whether photographer/rights-holder metadata exists.
        details: Additional free-form details (counts, coverage notes).
    """

    has_bounding_boxes: bool = False
    has_part_keypoints: bool = False
    has_hierarchical_labels: bool = False
    has_splits: bool = False
    has_geolocation: bool = False
    has_timestamps: bool = False
    has_photographer_metadata: bool = False
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class LicensingInfo:
    """Provenance, license terms, usage restrictions, and leakage assessment.

    Attributes:
        dataset_name: Short identifier (e.g. ``"nabirds"``, ``"birdsnap"``).
        official_name: Full official dataset title.
        license_name: Full license title.
        license_type: Short license type summary (e.g. ``"Non-Commercial Academic Research"``).
        source_url: Official download/source URL.
        citation: Preferred citation string.
        download_archive_size_gb: Archive download size in gigabytes.
        approx_uncompressed_size_gb: Approximate uncompressed size in GB.
        redistributable: Whether redistribution is allowed.
        commercial_use_allowed: Whether commercial use is allowed.
        known_limitations: List of known dataset limitations/caveats.
        potential_pretraining_overlap: Overlap classification (``"Documented"``,
            ``"Plausible"``, ``"Unknown"``).
        overlap_evidence: Evidence supporting the overlap classification.
        overlap_implication: Scientific implication of the overlap assessment.
        pretraining_leakage_risk: Alias for backward compatibility.
        leakage_assessment: Free-form leakage assessment text.
    """

    dataset_name: str
    official_name: str
    license_name: str
    license_type: str  # e.g. "Non-Commercial Research", "Flickr CC Mix", "Creative Commons"
    source_url: str
    citation: str
    download_archive_size_gb: float
    approx_uncompressed_size_gb: float
    redistributable: bool
    commercial_use_allowed: bool
    known_limitations: list[str] = field(default_factory=list)
    potential_pretraining_overlap: str = "Unknown"  # "Documented" / "Plausible" / "Unknown"
    overlap_evidence: str = ""
    overlap_implication: str = ""
    pretraining_leakage_risk: str = "Unknown"  # Alias for backward compatibility
    leakage_assessment: str = ""


class DatasetAdapter(ABC):
    """Abstract adapter defining the ingestion contract for dataset formats.

    Every concrete adapter must implement metadata loading, image/class/split
    retrieval, and provenance reporting. Adapters are expected to support both
    local-filesystem parsing and a curated-reference fallback when files are
    unavailable.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique identifier of the dataset.

        Returns:
            Lowercase short name (e.g. ``"nabirds"``, ``"birdsnap"``).
        """
        pass

    @abstractmethod
    def load_metadata(self) -> bool:
        """Load and parse dataset metadata from local files or manifests.

        Returns:
            ``True`` if metadata was successfully loaded (either from disk or
            curated reference fallback). ``False`` otherwise.
        """
        pass

    @abstractmethod
    def get_images(self) -> Sequence[ImageRecord]:
        """Return collection of parsed image records.

        Returns:
            Sequence of :class:`ImageRecord` objects. If metadata has not yet
            been loaded, this method should trigger loading.
        """
        pass

    @abstractmethod
    def get_classes(self) -> Sequence[ClassRecord]:
        """Return collection of class records.

        Returns:
            Sequence of :class:`ClassRecord` objects.
        """
        pass

    @abstractmethod
    def get_splits(self) -> dict[str, SplitInfo]:
        """Return split distributions.

        Returns:
            Mapping from split name to :class:`SplitInfo`.
        """
        pass

    @abstractmethod
    def get_annotations_inventory(self) -> AnnotationInventory:
        """Return inventory of available annotation types.

        Returns:
            :class:`AnnotationInventory` describing available annotations.
        """
        pass

    @abstractmethod
    def get_licensing_and_provenance(self) -> LicensingInfo:
        """Return dataset provenance, licensing terms, and leakage risk.

        Returns:
            :class:`LicensingInfo` with provenance and overlap classification.
        """
        pass
