"""CLI entry point and orchestrator for dataset reconnaissance."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

from vision_feature_lab.data.adapters.birdsnap import BirdsnapAdapter
from vision_feature_lab.data.adapters.inat2021 import INaturalistAdapter
from vision_feature_lab.data.adapters.nabirds import NABirdsAdapter
from vision_feature_lab.data.reconnaissance.analyzer import DatasetAnalyzer, ReconnaissanceProfile
from vision_feature_lab.data.reconnaissance.reporting import export_reconnaissance_artifacts
from vision_feature_lab.utils.io import load_yaml
from vision_feature_lab.utils.logging import get_logger, setup_logging
from vision_feature_lab.utils.seeds import set_seed

logger = get_logger("data.reconnaissance.runner")


def run_reconnaissance(
    dataset_name: str = "compare",
    config_path: Optional[str | Path] = None,
    data_dir: Optional[str | Path] = None,
    output_dir: str | Path = "reports/reconnaissance",
    max_inspect_images: Optional[int] = 500,
    seed: int = 42,
) -> List[ReconnaissanceProfile]:
    """Execute reconnaissance on selected candidate dataset(s).

    Args:
        dataset_name: 'nabirds', 'birdsnap', 'inat2021', or 'compare'/'all'.
        config_path: Optional YAML config path.
        data_dir: Optional local dataset directory path.
        output_dir: Output directory for reports and artifacts.
        max_inspect_images: Maximum local image files to inspect on disk.
        seed: Random seed.

    Returns:
        List of generated ReconnaissanceProfiles.
    """
    set_seed(seed)
    cfg = load_yaml(config_path) if config_path else {}

    target = cfg.get("dataset", dataset_name).lower()
    target_data_dir = cfg.get("data_dir", data_dir)
    out_dir = cfg.get("output_dir", output_dir)
    max_imgs = cfg.get("max_inspect_images", max_inspect_images)

    profiles: List[ReconnaissanceProfile] = []

    if target in ("compare", "all"):
        logger.info("Executing comparative reconnaissance across all candidate datasets (NABirds, Birdsnap, iNat2021 Aves)...")

        # 1. NABirds
        nabirds_adapter = NABirdsAdapter(root_dir=target_data_dir if target == "nabirds" else None)
        nabirds_analyzer = DatasetAnalyzer(nabirds_adapter, local_image_dir=target_data_dir if target == "nabirds" else None)
        profiles.append(nabirds_analyzer.analyze(max_inspect_images=max_imgs))

        # 2. Birdsnap
        birdsnap_adapter = BirdsnapAdapter(root_dir=target_data_dir if target == "birdsnap" else None)
        birdsnap_analyzer = DatasetAnalyzer(birdsnap_adapter, local_image_dir=target_data_dir if target == "birdsnap" else None)
        profiles.append(birdsnap_analyzer.analyze(max_inspect_images=max_imgs))

        # 3. iNaturalist 2021 (Aves Subset)
        inat_adapter = INaturalistAdapter(
            json_file=target_data_dir if target == "inat2021" else None,
            taxon_filter_class="Aves",
            images_per_species=50,
        )
        inat_analyzer = DatasetAnalyzer(inat_adapter)
        profiles.append(inat_analyzer.analyze(max_inspect_images=max_imgs))

    elif target == "nabirds":
        adapter = NABirdsAdapter(root_dir=target_data_dir)
        analyzer = DatasetAnalyzer(adapter, local_image_dir=target_data_dir)
        profiles.append(analyzer.analyze(max_inspect_images=max_imgs))

    elif target == "birdsnap":
        adapter = BirdsnapAdapter(root_dir=target_data_dir)
        analyzer = DatasetAnalyzer(adapter, local_image_dir=target_data_dir)
        profiles.append(analyzer.analyze(max_inspect_images=max_imgs))

    elif target in ("inat2021", "inat2021_aves"):
        adapter = INaturalistAdapter(
            json_file=target_data_dir,
            taxon_filter_class=cfg.get("taxon_filter_class", "Aves"),
            max_species=cfg.get("max_species"),
            images_per_species=cfg.get("images_per_species", 50),
        )
        analyzer = DatasetAnalyzer(adapter)
        profiles.append(analyzer.analyze(max_inspect_images=max_imgs))

    else:
        raise ValueError(f"Unknown dataset '{target}'. Choose from 'nabirds', 'birdsnap', 'inat2021', or 'compare'.")

    # Export machine-readable artifacts and reports
    artifacts = export_reconnaissance_artifacts(profiles, out_dir)
    logger.info(f"Reconnaissance completed successfully. Generated artifacts: {artifacts}")
    return profiles


def main() -> None:
    """CLI main entry point."""
    parser = argparse.ArgumentParser(
        description="Vision Feature Lab — Dataset Reconnaissance Utility (Milestone 0)"
    )
    parser.add_argument(
        "--dataset",
        choices=["nabirds", "birdsnap", "inat2021", "compare", "all"],
        default="compare",
        help="Candidate dataset to evaluate (default: 'compare' for comparative multi-dataset matrix)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Optional path to local dataset folder or metadata annotation file",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="reports/reconnaissance",
        help="Directory to write JSON/CSV/Markdown reports (default: reports/reconnaissance)",
    )
    parser.add_argument(
        "--inspect-images",
        type=int,
        default=500,
        help="Max local images to inspect on disk for corruptions/dimensions",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level",
    )

    args = parser.parse_args()
    setup_logging(level=args.log_level)

    try:
        run_reconnaissance(
            dataset_name=args.dataset,
            config_path=args.config,
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            max_inspect_images=args.inspect_images,
            seed=args.seed,
        )
    except Exception as e:
        logger.error(f"Reconnaissance failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
