"""CLI orchestrator for DINOv3 representation reconnaissance — Kaggle-only.

Local/CI execution is intentionally skipped (no download, no dummy).
The CLI exits gracefully with an informative message outside Kaggle.
On Kaggle 2×T4 it loads the real checkpoint and emits artifacts for
Decision Record 0003.

Example (Kaggle):
    $ representation-recon --variant vitb16 --output-dir reports/representation
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from vision_feature_lab.models.loader import _is_kaggle, load_dinov3
from vision_feature_lab.models.reporting import export_representation_artifacts
from vision_feature_lab.models.representations import (
    RepresentationConfig,
    inspect_representations,
)
from vision_feature_lab.utils.io import load_yaml
from vision_feature_lab.utils.logging import get_logger, setup_logging
from vision_feature_lab.utils.seeds import set_seed

logger = get_logger("models.runner")


def run_representation_reconnaissance(
    variant: str = "vitb16",
    weights: str = "facebook/dinov3-vitb16",
    input_resolution: int = 224,
    intermediate_layers: list[int] | None = None,
    batch_size: int = 2,
    output_dir: str | Path = "reports/representation",
    seed: int = 42,
    config_path: str | Path | None = None,
):
    """Execute representation reconnaissance — Kaggle-only.

    Loads the real DINOv3 checkpoint on Kaggle, creates a real image batch
    (or synthetic if no data), extracts candidate representations, profiles
    them and writes artifacts. Outside Kaggle it raises ``RuntimeError``
    which :func:`main` converts to a graceful skip.

    Args:
        variant: Model variant (e.g. ``"vitb16"``).
        weights: HF hub id or checkpoint path.
        input_resolution: Square input resolution.
        intermediate_layers: Intermediate blocks to profile.
        batch_size: Batch size for the probe forward.
        output_dir: Output directory for artifacts.
        seed: Random seed.
        config_path: Optional YAML overriding arguments.

    Returns:
        Tuple ``(profiles, load_info, artifacts)`` on Kaggle.

    Raises:
        RuntimeError: If not running on Kaggle.
    """
    if not _is_kaggle():
        raise RuntimeError(
            "Representation reconnaissance is Kaggle-only (no local/CI download). "
            "Run this inside Kaggle 2×T4 notebook; local `pytest`/CI intentionally skips it."
        )

    set_seed(seed)
    cfg = load_yaml(config_path) if config_path else {}

    variant = cfg.get("model", {}).get("variant", variant) if cfg else variant
    weights = cfg.get("model", {}).get("weights", weights) if cfg else weights
    rep_cfg_yaml = cfg.get("representation", {}) if cfg else {}
    input_resolution = rep_cfg_yaml.get("input_resolution", input_resolution)
    intermediate_layers = rep_cfg_yaml.get("intermediate_layers", intermediate_layers)
    if intermediate_layers is None:
        intermediate_layers = [3, 7, 11]
    out_dir = cfg.get("output_dir", output_dir)
    if cfg and "artifacts" in cfg:
        out_dir = cfg["artifacts"].get("output_directory", out_dir)

    logger.info(f"Loading DINOv3 {variant} ({weights}) on Kaggle")
    model, load_info = load_dinov3(
        variant=variant, weights=weights, input_resolution=input_resolution
    )

    # On Kaggle we need a real batch; for now use synthetic until Phase 4
    # provides a proper dataloader. This still exercises the real backbone.
    import torch

    batch = torch.randn(batch_size, 3, input_resolution, input_resolution)
    if torch.cuda.is_available():
        batch = batch.cuda()
        model = model.cuda()

    rep_config = RepresentationConfig(
        variant=variant,
        input_resolution=input_resolution,
        intermediate_layers=intermediate_layers,
    )
    profiles = inspect_representations(model, batch, config=rep_config)
    logger.info(f"Inspected {len(profiles)} representations for B={batch_size}")

    for p in profiles:
        logger.info(
            f"{p.name}: shape={p.shape} mean={p.mean:.4f} std={p.std:.4f} nan={p.has_nan} inf={p.has_inf}"
        )

    artifacts = export_representation_artifacts(profiles, load_info, out_dir)
    logger.info(f"Representation reconnaissance complete. Artifacts: {artifacts}")
    return profiles, load_info, artifacts


def main() -> None:
    """CLI entry point — gracefully skips outside Kaggle.

    Parses args and either runs on Kaggle or prints a skip message locally/CI
    (exit 0) so that ``ci.yml`` stays green without downloading.
    """
    parser = argparse.ArgumentParser(
        description="Vision Feature Lab — DINOv3 Representation Reconnaissance (Kaggle-only)"
    )
    parser.add_argument("--variant", type=str, default="vitb16")
    parser.add_argument("--weights", type=str, default="facebook/dinov3-vitb16")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--layers", type=int, nargs="+", default=[3, 7, 11])
    parser.add_argument("--output-dir", type=str, default="reports/representation")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--log-level", type=str, default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"]
    )
    args = parser.parse_args()
    setup_logging(level=args.log_level)

    if not _is_kaggle():
        logger.info(
            "Skipping representation reconnaissance: not on Kaggle (no download policy). "
            "This is expected locally/CI. Run on Kaggle 2×T4 to generate artifacts."
        )
        sys.exit(0)

    try:
        run_representation_reconnaissance(
            variant=args.variant,
            weights=args.weights,
            input_resolution=args.image_size,
            intermediate_layers=args.layers,
            batch_size=args.batch_size,
            output_dir=args.output_dir,
            seed=args.seed,
            config_path=args.config,
        )
    except Exception as e:
        logger.error(f"Representation reconnaissance failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
