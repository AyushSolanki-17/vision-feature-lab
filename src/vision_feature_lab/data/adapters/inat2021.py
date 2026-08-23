"""Adapter for iNaturalist 2021 and its candidate taxonomic subsets.

iNaturalist 2021 (Van Horn et al., CVPR 2021) comprises ~2.7M images across
10,000 species. It is far too large to use wholesale; Experiment 001 reserves
it for future scale/domain-generalization work. When used, it must be via a
documented reproducible subset — canonically the ``Aves`` class within
``train_mini`` (1,486 species × 50 images = 74,300 images).

This adapter parses COCO-formatted JSON annotations (categories, images,
annotations, licenses) and can filter by taxonomic class and per-species caps.
When no JSON is available it falls back to curated reference figures.

Example:
    >>> from vision_feature_lab.data.adapters.inat2021 import INaturalistAdapter
    >>> adapter = INaturalistAdapter(json_file=None, taxon_filter_class="Aves")
    >>> adapter.load_metadata()
    True
    >>> "train_mini_aves" in adapter.get_splits()
    True

References:
    Van Horn et al., Benchmarking Representation Learning for Natural World
    Image Collections, CVPR 2021.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from vision_feature_lab.data.adapters.base import (
    AnnotationInventory,
    ClassRecord,
    DatasetAdapter,
    ImageRecord,
    LicensingInfo,
    SplitInfo,
)
from vision_feature_lab.utils.logging import get_logger

logger = get_logger("data.adapters.inat2021")


class INaturalistAdapter(DatasetAdapter):
    """Adapter for parsing, profiling, and subsetting iNaturalist 2021.

    Supports both full-dataset and taxonomically filtered views (e.g.
    ``Aves``) and enforces per-species image caps for bounded experimental
    subsets.

    Attributes:
        json_file: Optional resolved path to a COCO-formatted JSON file.
        taxon_filter_class: Taxonomic class filter (e.g. ``"Aves"``); ``None``
            disables filtering.
        max_species: Optional cap on number of species included.
        images_per_species: Optional cap on images retained per species.
        _images: Internal list of parsed :class:`ImageRecord` objects.
        _classes: Internal mapping from category id to :class:`ClassRecord`.
        _splits: Internal mapping from split name to :class:`SplitInfo`.
        _annotations: Current :class:`AnnotationInventory`.
        _licenses: Mapping from license id to license metadata dict.
        _is_loaded: Whether metadata has been loaded.
    """

    def __init__(
        self,
        json_file: str | Path | None = None,
        taxon_filter_class: str | None = "Aves",
        max_species: int | None = None,
        images_per_species: int | None = None,
    ) -> None:
        """Initialize adapter.

        Args:
            json_file: Optional path to COCO-formatted JSON annotation file
                (e.g. ``train_mini.json``). If ``None`` or missing, curated
                reference figures are used.
            taxon_filter_class: Taxonomic class to filter (e.g. ``"Aves"``
                for birds). If ``None``, no filtering is applied.
            max_species: Optional cap on number of species retained after
                filtering. Applied deterministically in id order.
            images_per_species: Optional cap on number of images per species.
        """
        self.json_file = Path(json_file).resolve() if json_file else None
        self.taxon_filter_class = taxon_filter_class
        self.max_species = max_species
        self.images_per_species = images_per_species

        self._images: list[ImageRecord] = []
        self._classes: dict[str, ClassRecord] = {}
        self._splits: dict[str, SplitInfo] = {}
        self._annotations = AnnotationInventory()
        self._licenses: dict[int, dict[str, Any]] = {}
        self._is_loaded = False

    @property
    def name(self) -> str:
        """Unique dataset identifier including filter.

        Returns:
            ``"inat2021_aves"`` when filtered, ``"inat2021_full"`` otherwise.
        """
        if self.taxon_filter_class:
            return f"inat2021_{self.taxon_filter_class.lower()}"
        return "inat2021_full"

    def load_metadata(self) -> bool:
        """Load iNaturalist COCO JSON annotations if present.

        Parses ``categories``, ``images``, ``annotations``, and ``licenses``
        entries, applying taxonomic filtering and per-species caps. Falls
        back to curated reference if ``json_file`` is unset or missing.

        Returns:
            ``True`` on successful load (live or curated fallback).
        """
        if not self.json_file or not self.json_file.exists():
            logger.info(
                "No local JSON annotation file found for iNaturalist 2021. Using curated candidate profile."
            )
            self._load_curated_reference()
            self._is_loaded = True
            return True

        logger.info(
            f"Parsing iNaturalist JSON: {self.json_file} (filter: class={self.taxon_filter_class})"
        )
        with open(self.json_file, encoding="utf-8") as f:
            data = json.load(f)

        # 1. Parse licenses
        self._licenses = {lic.get("id", 0): lic for lic in data.get("licenses", [])}

        # 2. Parse categories
        matching_cat_ids: set[int | str] = set()
        self._classes = {}
        raw_cats = data.get("categories", [])

        for cat in raw_cats:
            cat_id = cat.get("id")
            c_class = cat.get("class", "")
            if self.taxon_filter_class and c_class != self.taxon_filter_class:
                continue

            matching_cat_ids.add(cat_id)
            rec = ClassRecord(
                class_id=str(cat_id),
                class_name=cat.get("common_name") or cat.get("name", f"Species_{cat_id}"),
                scientific_name=cat.get("name"),
                taxonomic_hierarchy={
                    "kingdom": cat.get("kingdom", ""),
                    "phylum": cat.get("phylum", ""),
                    "class": cat.get("class", ""),
                    "order": cat.get("order", ""),
                    "family": cat.get("family", ""),
                    "genus": cat.get("genus", ""),
                },
            )
            self._classes[str(cat_id)] = rec

            if self.max_species and len(self._classes) >= self.max_species:
                break

        # 3. Parse annotations to map image_id -> category_id
        img_to_cat: dict[int | str, str] = {}
        for ann in data.get("annotations", []):
            cat_id = ann.get("category_id")
            if cat_id in matching_cat_ids or str(cat_id) in self._classes:
                img_to_cat[ann.get("image_id")] = str(cat_id)

        # 4. Parse images
        self._images = []
        class_counts: dict[str, int] = defaultdict(int)
        has_geo = False
        has_dates = False

        for img in data.get("images", []):
            img_id = img.get("id")
            if img_id not in img_to_cat:
                continue

            cid = img_to_cat[img_id]
            if self.images_per_species and class_counts[cid] >= self.images_per_species:
                continue

            lic_id = img.get("license")
            lic_name = self._licenses.get(lic_id, {}).get("name", "Unknown")

            if img.get("latitude") is not None and img.get("longitude") is not None:
                has_geo = True
            if img.get("date"):
                has_dates = True

            cname = self._classes[cid].class_name if cid in self._classes else "Unknown"
            rec = ImageRecord(
                image_id=str(img_id),
                file_name=img.get("file_name", f"{img_id}.jpg"),
                class_id=cid,
                class_name=cname,
                split="train_mini"
                if "train_mini" in str(self.json_file)
                else "val"
                if "val" in str(self.json_file)
                else "train",
                width=img.get("width"),
                height=img.get("height"),
                license=lic_name,
                extra_metadata={
                    "latitude": img.get("latitude"),
                    "longitude": img.get("longitude"),
                    "date": img.get("date"),
                    "rights_holder": img.get("rights_holder"),
                },
            )
            self._images.append(rec)
            class_counts[cid] += 1

        for cid, count in class_counts.items():
            if cid in self._classes:
                self._classes[cid].image_count = count

        split_name = (
            "train_mini"
            if "train_mini" in str(self.json_file)
            else "val"
            if "val" in str(self.json_file)
            else "dataset"
        )
        self._splits = {
            split_name: SplitInfo(
                name=split_name,
                image_count=len(self._images),
                class_count=len(self._classes),
                percentage=100.0,
            )
        }

        self._annotations = AnnotationInventory(
            has_bounding_boxes=False,
            has_part_keypoints=False,
            has_hierarchical_labels=True,
            has_splits=True,
            has_geolocation=has_geo,
            has_timestamps=has_dates,
            has_photographer_metadata=True,
            details={
                "taxonomic_ranks_available": [
                    "kingdom",
                    "phylum",
                    "class",
                    "order",
                    "family",
                    "genus",
                    "specific_epithet",
                ],
                "total_species_in_subset": len(self._classes),
                "total_images_in_subset": len(self._images),
                "licenses_present": list({rec.license for rec in self._images if rec.license}),
            },
        )

        self._is_loaded = True
        logger.info(
            f"Loaded iNat2021 subset: {len(self._images)} images across {len(self._classes)} species."
        )
        return True

    def _load_curated_reference(self) -> None:
        """Load official published reference figures for iNaturalist 2021 Aves subset.

        Populates state with 1,486 bird species (74,300 train_mini + 14,860 val
        images), 7-level Linnaean taxonomy, and per-image CC licenses.
        """
        # iNat 2021 total: 10,000 species, 2.7M images in train, 500k in train_mini, 100k in val.
        # Aves (birds) class in iNat 2021 has exactly 1,486 species.
        num_bird_species = 1486
        images_per_species = 50  # in train_mini
        total_images = num_bird_species * images_per_species  # 74,300 images

        self._splits = {
            "train_mini_aves": SplitInfo(
                name="train_mini_aves",
                image_count=total_images,
                class_count=num_bird_species,
                percentage=83.33,
            ),
            "val_aves": SplitInfo(
                name="val_aves",
                image_count=num_bird_species * 10,  # 14,860 images
                class_count=num_bird_species,
                percentage=16.67,
            ),
        }

        self._annotations = AnnotationInventory(
            has_bounding_boxes=False,
            has_part_keypoints=False,
            has_hierarchical_labels=True,
            has_splits=True,
            has_geolocation=True,
            has_timestamps=True,
            has_photographer_metadata=True,
            details={
                "taxonomic_ranks": [
                    "kingdom",
                    "phylum",
                    "class",
                    "order",
                    "family",
                    "genus",
                    "species",
                ],
                "candidate_subset_definition": "Taxon Class: Aves (all bird species in iNat 2021 train_mini / val)",
                "full_inat2021_scale": "10,000 species, 2.7M images (~224 GB)",
                "train_mini_aves_scale": f"{num_bird_species} species, {total_images} images (~6.1 GB)",
                "val_aves_scale": f"{num_bird_species} species, 14,860 images (~1.2 GB)",
                "per_image_licenses": "CC0, CC-BY, CC-BY-NC",
            },
        )

        self._classes = {
            f"inat_aves_{i}": ClassRecord(
                class_id=f"inat_aves_{i}",
                class_name=f"iNat Bird Species {i}",
                taxonomic_hierarchy={"class": "Aves"},
                image_count=images_per_species,
            )
            for i in range(num_bird_species)
        }

        self._images = [
            ImageRecord(
                image_id=f"inat_aves_img_{i}",
                file_name=f"train_mini/aves_{i % num_bird_species}/{i:06d}.jpg",
                class_id=f"inat_aves_{i % num_bird_species}",
                class_name=f"iNat Bird Species {i % num_bird_species}",
                split="train_mini",
                width=800,
                height=600,
                license="CC-BY-NC",
            )
            for i in range(total_images)
        ]

    def get_images(self) -> Sequence[ImageRecord]:
        """Return parsed image records, loading metadata if necessary.

        Returns:
            Sequence of :class:`ImageRecord` objects.
        """
        if not self._is_loaded:
            self.load_metadata()
        return self._images

    def get_classes(self) -> Sequence[ClassRecord]:
        """Return parsed class records, loading metadata if necessary.

        Returns:
            Sequence of :class:`ClassRecord` objects.
        """
        if not self._is_loaded:
            self.load_metadata()
        return list(self._classes.values())

    def get_splits(self) -> dict[str, SplitInfo]:
        """Return split distributions, loading metadata if necessary.

        Returns:
            Mapping from split name to :class:`SplitInfo`.
        """
        if not self._is_loaded:
            self.load_metadata()
        return self._splits

    def get_annotations_inventory(self) -> AnnotationInventory:
        """Return annotation inventory, loading metadata if necessary.

        Returns:
            :class:`AnnotationInventory` describing available annotations.
        """
        if not self._is_loaded:
            self.load_metadata()
        return self._annotations

    def get_licensing_and_provenance(self) -> LicensingInfo:
        """Return iNaturalist 2021 provenance, license, and overlap assessment.

        Returns:
            :class:`LicensingInfo` with per-image CC licensing and
            ``"Plausible"`` pretraining overlap classification.
        """
        return LicensingInfo(
            dataset_name="inat2021_aves",
            official_name="iNaturalist 2021 Challenge (Aves Candidate Subset)",
            license_name="Creative Commons (CC0, CC-BY, CC-BY-NC per observation)",
            license_type="Per-Image Creative Commons",
            source_url="https://github.com/visipedia/inat_comp/tree/master/2021",
            citation="Van Horn, G., Cole, E., Beery, S., Wilber, K., Belongie, S., & Mac Aodha, O. (2021). Benchmarking Representation Learning for Natural World Image Collections. CVPR 2021.",
            download_archive_size_gb=6.1,  # Aves train_mini subset
            approx_uncompressed_size_gb=7.2,
            redistributable=True,
            commercial_use_allowed=False,  # Majority CC-BY-NC
            known_limitations=[
                "No bounding boxes or keypoint part annotations provided (whole-image classification only).",
                "Wild citizen-science imagery has variable quality, lighting, occlusions, and non-standard framing.",
                "Full dataset (224GB) is too massive; requires subsetting to Aves/train_mini.",
            ],
            potential_pretraining_overlap="Plausible",
            overlap_evidence="iNaturalist observation images are heavily crawled in standard open web-scale vision pretraining suites (e.g. LAION, DataComp).",
            overlap_implication="Subsequent scale/domain expansion candidate; prohibited as primary discovery dataset in Experiment 001.",
            pretraining_leakage_risk="Plausible",
            leakage_assessment="Plausible pretraining overlap due to open web crawling.",
        )
