"""Candidate subset selector and manifest generator for large datasets (e.g. iNaturalist 2021)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from vision_feature_lab.data.adapters.base import ImageRecord
from vision_feature_lab.utils.io import ensure_dir, save_json
from vision_feature_lab.utils.logging import get_logger

logger = get_logger("data.reconnaissance.subset")


@dataclass
class SubsetSpecification:
    """Specification of rules for constructing a candidate dataset subset."""

    dataset_name: str = "inat2021"
    split: str = "train_mini"
    taxonomic_filter_field: str = "class"
    taxonomic_filter_value: str = "Aves"
    max_species: Optional[int] = None
    max_images_per_species: Optional[int] = 50
    family_filter: Optional[List[str]] = None
    seed: int = 42
    rationale: str = "Bounded candidate bird subset matching fine-grained avifauna domain for comparative feature discovery without full 2.7M image download."


@dataclass
class SubsetManifest:
    """Reproducible manifest recording an extracted candidate subset."""

    specification: SubsetSpecification
    manifest_id: str
    total_images_selected: int
    total_species_selected: int
    selected_category_ids: List[str]
    selected_image_ids: List[str]
    creation_timestamp: str
    metadata_summary: Dict[str, Any] = field(default_factory=dict)

    def save(self, path: Path | str) -> Path:
        p = ensure_dir(path)
        data = asdict(self)
        return save_json(data, p)


class CandidateSubsetSelector:
    """Filters dataset records into a deterministic, reproducible candidate subset."""

    def __init__(self, spec: SubsetSpecification) -> None:
        self.spec = spec

    def select(self, images: Sequence[ImageRecord], categories: Sequence[Dict[str, Any]]) -> SubsetManifest:
        """Select records matching the subset specification.

        Args:
            images: All parsed image records.
            categories: Category metadata dictionaries.

        Returns:
            SubsetManifest describing the selected subset.
        """
        import datetime

        # 1. Filter categories by taxonomy
        matched_cats: List[Dict[str, Any]] = []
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
        per_cat_counts: Dict[str, int] = {cid: 0 for cid in valid_cat_ids}
        selected_images: List[ImageRecord] = []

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
                "mean_images_per_class": round(len(selected_images) / max(1, len(valid_cat_ids)), 2),
                "split_name": self.spec.split,
            },
        )

        logger.info(
            f"Generated Subset Manifest {manifest_id}: {manifest.total_images_selected} images across {manifest.total_species_selected} species."
        )
        return manifest
