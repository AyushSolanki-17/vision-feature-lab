"""Base data models and abstract adapter contract for candidate datasets."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


@dataclass
class ImageRecord:
    """Standardized representation of a single dataset sample."""

    image_id: str
    file_name: str
    class_id: str | int
    class_name: Optional[str] = None
    split: Optional[str] = None  # e.g., 'train', 'val', 'test'
    width: Optional[int] = None
    height: Optional[int] = None
    bounding_box: Optional[Tuple[float, float, float, float]] = None
    part_annotations: Optional[Dict[str, Any]] = None
    license: Optional[str] = None
    extra_metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ClassRecord:
    """Taxonomic or semantic class definition."""

    class_id: str | int
    class_name: str
    scientific_name: Optional[str] = None
    taxonomy_parent_id: Optional[str | int] = None
    taxonomic_hierarchy: Dict[str, str] = field(default_factory=dict)
    image_count: int = 0


@dataclass
class SplitInfo:
    """Dataset partition summary."""

    name: str
    image_count: int
    class_count: int
    percentage: float = 0.0


@dataclass
class AnnotationInventory:
    """Inventory of available labels and auxiliary annotations."""

    has_bounding_boxes: bool = False
    has_part_keypoints: bool = False
    has_hierarchical_labels: bool = False
    has_splits: bool = False
    has_geolocation: bool = False
    has_timestamps: bool = False
    has_photographer_metadata: bool = False
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class LicensingInfo:
    """Provenance, license terms, usage restrictions, and leakage assessment."""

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
    known_limitations: List[str] = field(default_factory=list)
    potential_pretraining_overlap: str = "Unknown"  # "Documented" / "Plausible" / "Unknown"
    overlap_evidence: str = ""
    overlap_implication: str = ""
    pretraining_leakage_risk: str = "Unknown"  # Alias for backward compatibility
    leakage_assessment: str = ""


class DatasetAdapter(ABC):
    """Abstract adapter defining the ingestion contract for dataset formats."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique identifier of the dataset."""
        pass

    @abstractmethod
    def load_metadata(self) -> bool:
        """Load and parse dataset metadata from local files or manifests."""
        pass

    @abstractmethod
    def get_images(self) -> Sequence[ImageRecord]:
        """Return collection of parsed image records."""
        pass

    @abstractmethod
    def get_classes(self) -> Sequence[ClassRecord]:
        """Return collection of class records."""
        pass

    @abstractmethod
    def get_splits(self) -> Dict[str, SplitInfo]:
        """Return split distributions."""
        pass

    @abstractmethod
    def get_annotations_inventory(self) -> AnnotationInventory:
        """Return inventory of available annotation types."""
        pass

    @abstractmethod
    def get_licensing_and_provenance(self) -> LicensingInfo:
        """Return dataset provenance, licensing terms, and leakage risk."""
        pass
