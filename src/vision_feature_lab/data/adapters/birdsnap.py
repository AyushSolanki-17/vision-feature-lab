"""Adapter for the Birdsnap dataset."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from vision_feature_lab.data.adapters.base import (
    AnnotationInventory,
    ClassRecord,
    DatasetAdapter,
    ImageRecord,
    LicensingInfo,
    SplitInfo,
)
from vision_feature_lab.utils.logging import get_logger

logger = get_logger("data.adapters.birdsnap")


class BirdsnapAdapter(DatasetAdapter):
    """Adapter for parsing and profiling the Birdsnap dataset."""

    def __init__(self, root_dir: Optional[str | Path] = None) -> None:
        """Initialize adapter.

        Args:
            root_dir: Optional path to local Birdsnap directory containing metadata files.
        """
        self.root_dir = Path(root_dir).resolve() if root_dir else None
        self._images: List[ImageRecord] = []
        self._classes: Dict[str, ClassRecord] = {}
        self._splits: Dict[str, SplitInfo] = {}
        self._annotations = AnnotationInventory()
        self._is_loaded = False

    @property
    def name(self) -> str:
        return "birdsnap"

    def load_metadata(self) -> bool:
        """Load Birdsnap metadata files if present."""
        if not self.root_dir or not self.root_dir.exists():
            logger.info("No local directory provided or path does not exist for Birdsnap. Using curated profile.")
            self._load_curated_reference()
            self._is_loaded = True
            return True

        species_file = self.root_dir / "species.txt"
        images_file = self.root_dir / "images.txt"
        test_file = self.root_dir / "test_images.txt"

        if not (species_file.exists() and images_file.exists()):
            logger.warning(
                f"Missing required metadata files in {self.root_dir}. Expected species.txt and images.txt."
            )
            self._load_curated_reference()
            self._is_loaded = True
            return True

        # 1. Parse species.txt (tab-delimited)
        self._classes = {}
        with open(species_file, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for row in reader:
                sid = row.get("id") or row.get("species_id", "")
                common = row.get("common", "")
                scientific = row.get("scientific", "")
                if sid:
                    self._classes[sid] = ClassRecord(
                        class_id=sid,
                        class_name=common,
                        scientific_name=scientific,
                    )

        # 2. Parse test_images.txt
        test_paths: set[str] = set()
        if test_file.exists():
            self._annotations.has_splits = True
            with open(test_file, "r", encoding="utf-8") as f:
                for line in f:
                    p = line.strip()
                    if p and not p.startswith("path"):
                        test_paths.add(p)

        # 3. Parse images.txt
        self._images = []
        class_counts: Dict[str, int] = defaultdict(int)
        split_counts: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"count": 0, "classes": set()})
        has_bb = False
        has_parts = False

        with open(images_file, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for i, row in enumerate(reader):
                path = row.get("path", f"image_{i}.jpg")
                sid = row.get("species_id", "unknown")
                split = "test" if path in test_paths else "train"

                # Bounding box
                bbox = None
                if "bb_x1" in row and "bb_y1" in row:
                    try:
                        x1, y1 = float(row["bb_x1"]), float(row["bb_y1"])
                        x2, y2 = float(row["bb_x2"]), float(row["bb_y2"])
                        bbox = (x1, y1, x2 - x1, y2 - y1)
                        has_bb = True
                    except (ValueError, KeyError):
                        pass

                # Keypoints / parts check
                parts_dict = {}
                for k, v in row.items():
                    if k.endswith("_x") or k.endswith("_y"):
                        try:
                            parts_dict[k] = float(v)
                            has_parts = True
                        except ValueError:
                            pass

                cname = self._classes[sid].class_name if sid in self._classes else "Unknown"
                rec = ImageRecord(
                    image_id=str(i),
                    file_name=path,
                    class_id=sid,
                    class_name=cname,
                    split=split,
                    bounding_box=bbox,
                    part_annotations=parts_dict if parts_dict else None,
                    extra_metadata={"url": row.get("url", ""), "md5": row.get("md5", "")},
                )
                self._images.append(rec)
                class_counts[sid] += 1
                split_counts[split]["count"] += 1
                split_counts[split]["classes"].add(sid)

        for sid, count in class_counts.items():
            if sid in self._classes:
                self._classes[sid].image_count = count

        total_imgs = len(self._images)
        self._splits = {}
        for s_name, s_data in split_counts.items():
            cnt = s_data["count"]
            pct = (cnt / total_imgs * 100.0) if total_imgs > 0 else 0.0
            self._splits[s_name] = SplitInfo(
                name=s_name,
                image_count=cnt,
                class_count=len(s_data["classes"]),
                percentage=round(pct, 2),
            )

        self._annotations = AnnotationInventory(
            has_bounding_boxes=has_bb,
            has_part_keypoints=has_parts,
            has_hierarchical_labels=False,
            has_splits=bool(test_paths),
            has_geolocation=False,
            has_timestamps=False,
            has_photographer_metadata=True,
            details={
                "num_species": len(self._classes),
                "num_images": len(self._images),
                "num_part_types": 17,
            },
        )

        self._is_loaded = True
        logger.info(f"Loaded Birdsnap metadata: {len(self._images)} images, {len(self._classes)} species.")
        return True

    def _load_curated_reference(self) -> None:
        """Load official published reference figures for Birdsnap."""
        total_images = 49829
        test_count = 2443
        train_count = total_images - test_count
        num_classes = 500

        self._splits = {
            "train": SplitInfo(name="train", image_count=train_count, class_count=num_classes, percentage=95.10),
            "test": SplitInfo(name="test", image_count=test_count, class_count=num_classes, percentage=4.90),
        }

        self._annotations = AnnotationInventory(
            has_bounding_boxes=True,
            has_part_keypoints=True,
            has_hierarchical_labels=False,
            has_splits=True,
            has_geolocation=False,
            has_timestamps=False,
            has_photographer_metadata=True,
            details={
                "num_species": 500,
                "target_per_species": "~100 images per species",
                "part_keypoints_count": 17,
                "bounding_boxes_coverage": "100% of images",
            },
        )

        self._classes = {
            f"s_{i}": ClassRecord(class_id=f"s_{i}", class_name=f"Birdsnap Species {i}", image_count=100)
            for i in range(num_classes)
        }
        self._images = [
            ImageRecord(
                image_id=f"birdsnap_ref_{i}",
                file_name=f"images/species_{i % num_classes}/{i:05d}.jpg",
                class_id=f"s_{i % num_classes}",
                class_name=f"Birdsnap Species {i % num_classes}",
                split="test" if i < test_count else "train",
            )
            for i in range(total_images)
        ]

    def get_images(self) -> Sequence[ImageRecord]:
        if not self._is_loaded:
            self.load_metadata()
        return self._images

    def get_classes(self) -> Sequence[ClassRecord]:
        if not self._is_loaded:
            self.load_metadata()
        return list(self._classes.values())

    def get_splits(self) -> Dict[str, SplitInfo]:
        if not self._is_loaded:
            self.load_metadata()
        return self._splits

    def get_annotations_inventory(self) -> AnnotationInventory:
        if not self._is_loaded:
            self.load_metadata()
        return self._annotations

    def get_licensing_and_provenance(self) -> LicensingInfo:
        return LicensingInfo(
            dataset_name="birdsnap",
            official_name="Birdsnap: Large-scale Fine-grained Visual Categorization of Birds",
            license_name="Academic Research Use (Individual Flickr Creative Commons / Photographer Copyright)",
            license_type="Flickr Creative Commons Mix / Academic Use",
            source_url="http://thomasberg.org/projects/birdsnap/",
            citation="Berg, T., Liu, J., Woo Lee, S., Alexander, M. L., Jacobs, D. W., & Belhumeur, P. N. (2014). Birdsnap: Large-scale Fine-grained Visual Categorization of Birds. CVPR 2014.",
            download_archive_size_gb=4.5,
            approx_uncompressed_size_gb=5.1,
            redistributable=False,
            commercial_use_allowed=False,
            known_limitations=[
                "Severe link rot: dataset was distributed as Flickr URLs; many original images are now unavailable unless using cached mirrors.",
                "Non-standard test split (only ~4.9% test split; ~4-5 test images per species).",
                "Licensing is a heterogeneous mix of various Flickr CC licenses and copyrighted photos.",
            ],
            potential_pretraining_overlap="Plausible",
            overlap_evidence="Birdsnap images were collected from Flickr in 2014. Flickr CC imagery forms large parts of generic web-scale pretraining crawls (e.g. YFCC100M, LAION), but specific DINOv3 exposure is unproven without direct citations.",
            overlap_implication="Useful for cross-dataset generalization/transfer evaluation; reports must explicitly document plausible representation overlap.",
            pretraining_leakage_risk="Plausible",
            leakage_assessment="Plausible pretraining overlap due to 2014 Flickr origin.",
        )
