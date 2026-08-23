"""CLI orchestrator for DINOv3 representation reconnaissance (Phase 3).

Implements tasks 3.1-3.11 end-to-end using the dummy-only no-download policy:
load :class:`DummyDINOv3`, run a synthetic batch through it, inspect candidate
representations (CLS, patch, register, intermediate layers), compute statistics,
compare, and emit artifacts for Decision Record 0003.

Real DINOv3 checkpoint download is intentionally disabled on local/CI; it is
Kaggle-only. This runner always uses dummy and never accesses the network.

Example CLI:
    $ python -m vision_feature_lab.models.runner --output-dir reports/representation
    $ representation-recon --output-dir reports/representation --image-size 224
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from vision_feature_lab.models.loader import load_dinov3
from vision_feature_lab.models.reporting import export_representation_artifacts
from vision_feature_lab.models.representations import (
    RepresentationConfig,
    inspect_representations,
)
from vision_feature_lab.utils.io import load_yaml
from vision_feature_lab.utils.logging import get_logger, setup_logging
from vision_feature_lab.utils.seeds import set_seed

logger = get_logger("models.runner")


def _make_dummy_batch(batch_size: int = 2, resolution: int = 224, channels: int = 3):
    """Create a dummy image batch for forward pass.

    Uses NumPy if available, else tries PyTorch, else falls back to nested lists.

    Args:
        batch_size: Number of images in batch.
        resolution: Square image resolution.
        channels: Number of channels (3 for RGB).

    Returns:
        Array/tensor of shape ``(B, C, H, W)`` suitable for model forward.
    """
    try:
        import numpy as np

        rng = np.random.default_rng(0)
        return rng.standard_normal((batch_size, channels, resolution, resolution)).astype("float32")
    except ImportError:
        pass
    try:
        import torch

        return torch.randn(batch_size, channels, resolution, resolution)
    except ImportError:
        pass
    # Pure python fallback (DummyDINOv3 handles it)
    return [[[0.0] * resolution] * resolution] * batch_size  # type: ignore


def run_representation_reconnaissance(
    variant: str = "vitb16",
    weights: str = "dummy",
    input_resolution: int = 224,
    intermediate_layers: list[int] | None = None,
    batch_size: int = 2,
    output_dir: str | Path = "reports/representation",
    force_dummy: bool = True,
    seed: int = 42,
    config_path: str | Path | None = None,
):
    """Execute full representation reconnaissance (dummy-only).

    Always uses :class:`DummyDINOv3` under the no-download policy; creates a
    synthetic NumPy batch, extracts all candidate representations, computes
    profiles, compares, and writes artifacts. No network or checkpoint I/O
    occurs.

    Args:
        variant: Model variant string (e.g. ``"vitb16"``).
        weights: Weight identifier (ignored locally; always ``"dummy"``).
        input_resolution: Square input resolution.
        intermediate_layers: List of intermediate layer indices to inspect.
        batch_size: Batch size for synthetic dummy forward.
        output_dir: Output directory for artifacts.
        force_dummy: Always ``True`` locally/CI (kept for API compat).
        seed: Random seed for reproducibility.
        config_path: Optional YAML path overriding arguments. Recognized keys:
            ``model.variant``, ``model.weights``, ``representation.input_resolution``,
            ``representation.intermediate_layers``, ``output_dir``.

    Returns:
        Tuple of ``(profiles, load_info, artifacts)`` where ``profiles`` is a
        list of :class:`RepresentationProfile`, ``load_info`` is
        :class:`DINOv3LoadInfo` (always dummy), and ``artifacts`` is the dict
        returned by :func:`export_representation_artifacts`.

    Example:
        >>> profiles, info, arts = run_representation_reconnaissance(output_dir="/tmp/rep")  # doctest: +SKIP
        >>> len(profiles) >= 3  # doctest: +SKIP
        True
    """
    set_seed(seed)
    cfg = load_yaml(config_path) if config_path else {}

    # Resolve from YAML if present (nested keys)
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

    logger.info(
        f"Loading DINOv3 {variant} (dummy-only policy, weights='{weights}' ignored, force_dummy={force_dummy})"
    )
    model, load_info = load_dinov3(
        variant=variant,
        weights="dummy",
        input_resolution=input_resolution,
        force_dummy=True,
    )

    batch = _make_dummy_batch(batch_size=batch_size, resolution=input_resolution)
    logger.info(f"Created dummy batch shape: {getattr(batch, 'shape', 'unknown')}")

    rep_config = RepresentationConfig(
        variant=variant,
        input_resolution=input_resolution,
        intermediate_layers=intermediate_layers,
    )
    profiles = inspect_representations(model, batch, config=rep_config)
    logger.info(
        f"Inspected {len(profiles)} representations: {[p.name for p in profiles]} for B={batch_size}"
    )

    # Log per-representation health
    for p in profiles:
        logger.info(
            f"{p.name}: shape={p.shape} mean={p.mean:.4f} std={p.std:.4f} nan={p.has_nan} inf={p.has_inf}"
        )

    artifacts = export_representation_artifacts(profiles, load_info, out_dir)
    logger.info(f"Representation reconnaissance complete. Artifacts: {artifacts}")
    return profiles, load_info, artifacts


def main() -> None:
    """CLI entry point for ``representation-recon`` (dummy-only, no download).

    Parses arguments and delegates to :func:`run_representation_reconnaissance`.
    The ``--weights`` flag is accepted for API compat but ignored; dummy is
    always used locally/CI. Real checkpoints are Kaggle-only.
    """
    parser = argparse.ArgumentParser(
        description="Vision Feature Lab — DINOv3 Representation Reconnaissance (Phase 3, dummy-only, no download)"
    )
    parser.add_argument(
        "--variant",
        type=str,
        default="vitb16",
        help="Model variant (e.g. vitb16, vits16)",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="dummy",
        help="Weight identifier (ignored locally, dummy-only)",
    )
    parser.add_argument("--image-size", type=int, default=224, help="Square input resolution")
    parser.add_argument("--batch-size", type=int, default=2, help="Dummy batch size")
    parser.add_argument(
        "--layers",
        type=int,
        nargs="+",
        default=[3, 7, 11],
        help="Intermediate layers to inspect",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="reports/representation",
        help="Output directory",
    )
    parser.add_argument("--config", type=str, default=None, help="YAML config path")
    parser.add_argument(
        "--force-dummy",
        action="store_true",
        default=True,
        help="Force dummy model (always true locally/CI)",
    )
    parser.add_argument(
        "--no-force-dummy",
        dest="force_dummy",
        action="store_false",
        help="Disable dummy (ignored, Kaggle-only)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    args = parser.parse_args()
    setup_logging(level=args.log_level)
    try:
        run_representation_reconnaissance(
            variant=args.variant,
            weights=args.weights,
            input_resolution=args.image_size,
            intermediate_layers=args.layers,
            batch_size=args.batch_size,
            output_dir=args.output_dir,
            force_dummy=args.force_dummy,
            seed=args.seed,
            config_path=args.config,
        )
    except Exception as e:
        logger.error(f"Representation reconnaissance failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
