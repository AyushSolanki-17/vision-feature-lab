"""CLI entry point and orchestrator for dataset reconnaissance.

This module ties together dataset adapters, :class:`DatasetAnalyzer`, and
reporting to produce all Milestone 0 (Dataset Reconnaissance) artifacts. It
exposes both a programmatic :func:`run_reconnaissance` function and a CLI
via :func:`main` (registered as the ``dataset-recon`` entry point).

Example:
    >>> from vision_feature_lab.data.reconnaissance.runner import run_reconnaissance
    >>> profiles = run_reconnaissance(dataset_name="compare", output_dir="/tmp/out")  # doctest: +SKIP
    >>> len(profiles)  # doctest: +SKIP
    3

    CLI:
        $ dataset-recon --dataset compare --output-dir reports/reconnaissance
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from vision_feature_lab.data.adapters.birdsnap import BirdsnapAdapter
from vision_feature_lab.data.adapters.inat2021 import INaturalistAdapter
from vision_feature_lab.data.adapters.nabirds import NABirdsAdapter
from vision_feature_lab.data.reconnaissance.analyzer import (
    DatasetAnalyzer,
    ReconnaissanceProfile,
)
from vision_feature_lab.data.reconnaissance.reporting import (
    export_reconnaissance_artifacts,
)
from vision_feature_lab.utils.io import load_yaml
from vision_feature_lab.utils.logging import get_logger, setup_logging
from vision_feature_lab.utils.seeds import set_seed

logger = get_logger("data.reconnaissance.runner")


def run_reconnaissance(
    dataset_name: str = "compare",
    config_path: str | Path | None = None,
    data_dir: str | Path | None = None,
    output_dir: str | Path = "reports/reconnaissance",
    max_inspect_images: int | None = 500,
    seed: int = 42,
) -> list[ReconnaissanceProfile]:
    """Execute reconnaissance on selected candidate dataset(s).

    Instantiates the appropriate :class:`DatasetAdapter` and
    :class:`DatasetAnalyzer` for the requested dataset(s), computes
    :class:`ReconnaissanceProfile` objects, and persists JSON/CSV/Markdown
    artifacts to ``output_dir``.

    Configuration is resolved with precedence: YAML ``config_path`` overrides
    explicit arguments, which in turn override defaults. CLI arguments are
    typically passed directly; YAML is useful for reproducible batch runs.

    Args:
        dataset_name: Which dataset(s) to analyze. ``"nabirds"``,
            ``"birdsnap"``, ``"inat2021"``/``"inat2021_aves"`` for single
            datasets, or ``"compare"``/``"all"`` for the full comparative
            matrix (default ``"compare"``).
        config_path: Optional path to a YAML config file. Recognized keys:
            ``dataset``, ``data_dir``, ``output_dir``, ``max_inspect_images``,
            ``taxon_filter_class``, ``max_species``, ``images_per_species``.
        data_dir: Optional local dataset directory or annotation-file path.
            For NABirds/Birdsnap this is a folder; for iNaturalist it is a
            COCO JSON file.
        output_dir: Output directory for reports and artifacts.
        max_inspect_images: Maximum local image files to inspect on disk per
            dataset. ``None`` means no limit.
        seed: Random seed set via :func:`vision_feature_lab.utils.seeds.set_seed`
            for deterministic ordering.

    Returns:
        List of generated :class:`ReconnaissanceProfile` objects (one per
        dataset analyzed).

    Raises:
        ValueError: If ``dataset_name`` is not a recognized value.
        FileNotFoundError: If ``config_path`` is provided but does not exist
            (raised by :func:`load_yaml`).

    Example:
        >>> profiles = run_reconnaissance(dataset_name="nabirds", output_dir="/tmp/nabirds")  # doctest: +SKIP
        >>> profiles[0].total_images  # doctest: +SKIP
        48562
    """
    set_seed(seed)
    cfg = load_yaml(config_path) if config_path else {}

    target = cfg.get("dataset", dataset_name).lower()
    target_data_dir = cfg.get("data_dir", data_dir)
    out_dir = cfg.get("output_dir", output_dir)
    max_imgs = cfg.get("max_inspect_images", max_inspect_images)

    profiles: list[ReconnaissanceProfile] = []

    if target in ("compare", "all"):
        logger.info(
            "Executing comparative reconnaissance across all candidate datasets (NABirds, Birdsnap, iNat2021 Aves)..."
        )

        # 1. NABirds
        nabirds_adapter = NABirdsAdapter(root_dir=target_data_dir if target == "nabirds" else None)
        nabirds_analyzer = DatasetAnalyzer(
            nabirds_adapter,
            local_image_dir=target_data_dir if target == "nabirds" else None,
        )
        profiles.append(nabirds_analyzer.analyze(max_inspect_images=max_imgs))

        # 2. Birdsnap
        birdsnap_adapter = BirdsnapAdapter(
            root_dir=target_data_dir if target == "birdsnap" else None
        )
        birdsnap_analyzer = DatasetAnalyzer(
            birdsnap_adapter,
            local_image_dir=target_data_dir if target == "birdsnap" else None,
        )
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
        raise ValueError(
            f"Unknown dataset '{target}'. Choose from 'nabirds', 'birdsnap', 'inat2021', or 'compare'."
        )

    # Export machine-readable artifacts and reports
    artifacts = export_reconnaissance_artifacts(profiles, out_dir)
    logger.info(f"Reconnaissance completed successfully. Generated artifacts: {artifacts}")
    return profiles


def main() -> None:
    """CLI main entry point for ``dataset-recon``.

    Parses command-line arguments via :mod:`argparse`, configures logging,
    and delegates to :func:`run_reconnaissance`. Exits with status 1 on
    failure.

    CLI Args:
        --dataset: Candidate dataset to evaluate (choices: nabirds, birdsnap,
            inat2021, compare, all).
        --config: Path to YAML configuration file.
        --data-dir: Optional path to local dataset folder or annotation file.
        --output-dir: Directory for JSON/CSV/Markdown reports.
        --inspect-images: Max local images to inspect on disk.
        --seed: Random seed for reproducibility.
        --log-level: Logging verbosity (DEBUG, INFO, WARNING, ERROR).
    """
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
