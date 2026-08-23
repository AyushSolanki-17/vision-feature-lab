"""Sanity checks for dataset reconnaissance pipeline."""

from __future__ import annotations

from pathlib import Path
from vision_feature_lab.data.adapters.base import ImageRecord
from vision_feature_lab.data.reconnaissance.runner import run_reconnaissance
from vision_feature_lab.data.reconnaissance.subset import (
    CandidateSubsetSelector,
    SubsetSpecification,
)


def test_reconnaissance_pipeline(tmp_path: Path):
    """Verify that comparative reconnaissance executes and writes all artifacts."""
    profiles = run_reconnaissance(dataset_name="compare", output_dir=tmp_path)
    assert len(profiles) == 3

    assert (tmp_path / "reconnaissance_profiles.json").exists()
    assert (tmp_path / "dataset_comparison.csv").exists()
    assert (tmp_path / "dataset_reconnaissance_report.md").exists()


def test_inat_candidate_subset_selector():
    """Verify deterministic candidate subset filtering logic."""
    categories = [
        {"id": "1", "class": "Aves"},
        {"id": "2", "class": "Mammalia"},
    ]
    images = [
        ImageRecord(image_id="img_1", file_name="1.jpg", class_id="1"),
        ImageRecord(image_id="img_2", file_name="2.jpg", class_id="2"),
    ]

    spec = SubsetSpecification(
        dataset_name="inat2021",
        taxonomic_filter_field="class",
        taxonomic_filter_value="Aves",
    )
    selector = CandidateSubsetSelector(spec)
    manifest = selector.select(images, categories)

    assert manifest.total_species_selected == 1
    assert manifest.total_images_selected == 1
    assert "img_1" in manifest.selected_image_ids
