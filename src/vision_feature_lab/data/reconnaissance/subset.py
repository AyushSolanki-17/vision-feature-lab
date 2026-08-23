"""Candidate subset selector and manifest generator for large datasets.

This module provides deterministic filtering for datasets that are too large
to use in full (e.g. iNaturalist 2021 with 2.7M images). Given a
:class:`SubsetSpecification` and a collection of :class:`ImageRecord` and
category dictionaries, it selects a reproducible subset and emits a
:class:`SubsetManifest` whose ``manifest_id`` is a deterministic hash of the
selection parameters and counts.

Example:
    >>> from vision_feature_lab.data.reconnaissance.subset import CandidateSubsetSelector, SubsetSpecification
    >>> from vision_feature_lab.data.adapters.base import ImageRecord
    >>> spec = SubsetSpecification(taxonomic_filter_value="Aves", max_images_per_species=50)
    >>> selector = CandidateSubsetSelector(spec)
    >>> manifest = selector.select(images, categories)  # doctest: +SKIP
    >>> manifest.total_images_selected  # doctest: +SKIP
    74300
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from vision_feature_lab.data.adapters.base import ImageRecord
from vision_feature_lab.utils.io import ensure_dir, save_json
from vision_feature_lab.utils.logging import get_logger

logger = get_logger("data.reconnaissance.subset")


@dataclass
class SubsetSpecification:
    """Specification of rules for constructing a candidate dataset subset.

    Attributes:
        dataset_name: Short dataset identifier (e.g. ``"inat2021"``).
        split: Split name the subset is derived from (e.g. ``"train_mini"``).
        taxonomic_filter_field: Category dict key to filter on (e.g. ``"class"``).
        taxonomic_filter_value: Required value for the filter field (e.g. ``"Aves"``).
        max_species: Optional cap on number of species retained.
        max_images_per_species: Optional cap on images per species.
        family_filter: Optional allow-list of family names.
        seed: Random seed for deterministic shuffling (reserved for future use).
        rationale: Human-readable justification for this subset definition.
    """

    dataset_name: str = "inat2021"
    split: str = "train_mini"
    taxonomic_filter_field: str = "class"
    taxonomic_filter_value: str = "Aves"
    max_species: int | None = None
    max_images_per_species: int | None = 50
    family_filter: list[str] | None = None
    seed: int = 42
    rationale: str = "Bounded candidate bird subset matching fine-grained avifauna domain for comparative feature discovery without full 2.7M image download."


@dataclass
class SubsetManifest:
    """Reproducible manifest recording an extracted candidate subset.

    Attributes:
        specification: The :class:`SubsetSpecification` used for selection.
        manifest_id: Deterministic 16-char hex hash of selection parameters.
        total_images_selected: Number of images in the selected subset.
        total_species_selected: Number of distinct species in the subset.
        selected_category_ids: Sorted list of selected category ids.
        selected_image_ids: List of selected image ids (input order).
        creation_timestamp: ISO 8601 timestamp of manifest creation.
        metadata_summary: Additional summary statistics (e.g. mean images/class).
    """

    specification: SubsetSpecification
    manifest_id: str
    total_images_selected: int
    total_species_selected: int
    selected_category_ids: list[str]
    selected_image_ids: list[str]
    creation_timestamp: str
    metadata_summary: dict[str, Any] = field(default_factory=dict)

    def save(self, path: Path | str) -> Path:
        """Persist this manifest to JSON.

        Args:
            path: File path where the manifest should be written. Parent
                directories are created as needed.

        Returns:
            Resolved :class:`pathlib.Path` of the saved file.
        """
        p = ensure_dir(path)
        data = asdict(self)
        return save_json(data, p)


class CandidateSubsetSelector:
    """Filters dataset records into a deterministic, reproducible candidate subset.

    Filtering is performed in id-sorted order so that successive invocations
    with the same specification and inputs produce identical manifests and ids.

    Attributes:
        spec: The :class:`SubsetSpecification` governing selection.
    """

    def __init__(self, spec: SubsetSpecification) -> None:
        """Initialize selector.

        Args:
            spec: Subset specification defining filter rules and caps.
        """
        self.spec = spec

    def select(
        self, images: Sequence[ImageRecord], categories: Sequence[dict[str, Any]]
    ) -> SubsetManifest:
        """Select records matching the subset specification.

        Args:
            images: All parsed image records to filter.
            categories: Category metadata dictionaries (each must contain at
                least ``"id"`` and the field named by
                :attr:`SubsetSpecification.taxonomic_filter_field`).

        Returns:
            :class:`SubsetManifest` describing the deterministically selected
            subset, including a content hash id for provenance tracking.

        Example:
            >>> spec = SubsetSpecification(max_species=100, max_images_per_species=10)  # doctest: +SKIP
            >>> selector = CandidateSubsetSelector(spec)  # doctest: +SKIP
            >>> manifest = selector.select(all_images, all_categories)  # doctest: +SKIP
        """
        import datetime

        # 1. Filter categories by taxonomy
        matched_cats: list[dict[str, Any]] = []
        for cat in categories:
            t_val = cat.get(self.spec.taxonomic_filter_field, "")
            if t_val == self.spec.taxonomic_filter_value:
                if self.spec.family_filter:
                    fam = cat.get("family", "")
                    if fam not in self.spec.family_filter:
                        continue
                matched_cats.append(cat)

        # Sort deterministically by id
        matched_cats.sort(key=lambda c: str(c.get("id", "")))
        if self.spec.max_species:
            matched_cats = matched_cats[: self.spec.max_species]

        valid_cat_ids = {str(c.get("id")) for c in matched_cats}

        # 2. Select images
        per_cat_counts: dict[str, int] = dict.fromkeys(valid_cat_ids, 0)
        selected_images: list[ImageRecord] = []

        for img in images:
            cid = str(img.class_id)
            if cid in valid_cat_ids:
                if (
                    self.spec.max_images_per_species is None
                    or per_cat_counts[cid] < self.spec.max_images_per_species
                ):
                    selected_images.append(img)
                    per_cat_counts[cid] += 1

        # Compute deterministic manifest ID
        hash_input = f"{self.spec.dataset_name}:{self.spec.taxonomic_filter_value}:{len(valid_cat_ids)}:{len(selected_images)}:{self.spec.seed}"
        manifest_id = hashlib.sha256(hash_input.encode()).hexdigest()[:16]

        manifest = SubsetManifest(
            specification=self.spec,
            manifest_id=manifest_id,
            total_images_selected=len(selected_images),
            total_species_selected=len(valid_cat_ids),
            selected_category_ids=sorted(list(valid_cat_ids)),
            selected_image_ids=[img.image_id for img in selected_images],
            creation_timestamp=datetime.datetime.now().isoformat(),
            metadata_summary={
                "mean_images_per_class": round(
                    len(selected_images) / max(1, len(valid_cat_ids)), 2
                ),
                "split_name": self.spec.split,
            },
        )

        logger.info(
            f"Generated Subset Manifest {manifest_id}: {manifest.total_images_selected} images across {manifest.total_species_selected} species."
        )
        return manifest
