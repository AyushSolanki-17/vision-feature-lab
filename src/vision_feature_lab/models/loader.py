"""DINOv3 ViT-B/16 model loader — Kaggle-only, no local download.

Real DINOv3 checkpoints are ~300 MB–1 GB and are intentionally **never**
fetched on developer machines or GitHub Actions. The loader raises an
informative error locally/CI; actual download and execution happens only
inside the Kaggle 2×T4 notebook (``kaggle/``).

This keeps ``pytest`` and ``ci.yml`` fast, hermetic and cheap.

Example (Kaggle only):
    >>> from vision_feature_lab.models.loader import load_dinov3  # doctest: +SKIP
    >>> model, info = load_dinov3(variant="vitb16", weights="facebook/dinov3-vitb16")  # doctest: +SKIP
    >>> info.is_dummy
    False
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from vision_feature_lab.utils.logging import get_logger

logger = get_logger("models.loader")


def _is_kaggle() -> bool:
    """Return True if running inside Kaggle kernels.

    Returns:
        True when ``KAGGLE_KERNEL_RUN_TYPE`` is set or ``/kaggle`` exists.
    """
    return bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or os.path.exists("/kaggle"))


@dataclass
class DINOv3LoadInfo:
    """Provenance record for a DINOv3 backbone load attempt.

    Attributes:
        variant: Short variant name (e.g. ``"vitb16"``).
        weight_id: Exact weight identifier (HF hub id or local path).
        is_dummy: Always ``False`` — dummy is removed (option A).
        patch_size: Patch size in pixels (16 for ViT-B/16).
        embed_dim: Token embedding dimension (768 for ViT-B).
        num_register_tokens: Number of register tokens (typically 4).
        input_resolution: Assumed square input resolution (e.g. 224).
        frozen: Whether parameters were frozen (always True per AGENTS.md §5.1).
        load_error: Optional error note if load failed.
    """

    variant: str
    weight_id: str
    is_dummy: bool = False
    patch_size: int = 16
    embed_dim: int = 768
    num_register_tokens: int = 4
    input_resolution: int = 224
    frozen: bool = True
    load_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-serializable dict representation.

        Returns:
            Dictionary with all provenance fields.
        """
        return {
            "variant": self.variant,
            "weight_id": self.weight_id,
            "is_dummy": self.is_dummy,
            "patch_size": self.patch_size,
            "embed_dim": self.embed_dim,
            "num_register_tokens": self.num_register_tokens,
            "input_resolution": self.input_resolution,
            "frozen": self.frozen,
            "load_error": self.load_error,
        }


def load_dinov3(
    variant: str = "vitb16",
    weights: str = "facebook/dinov3-vitb16",
    input_resolution: int = 224,
    freeze: bool = True,
) -> tuple[Any, DINOv3LoadInfo]:
    """Load a DINOv3 ViT backbone — Kaggle-only.

    This function **never** downloads on local/CI. It checks for a Kaggle
    runtime and raises otherwise, so ``pytest`` and ``ci.yml`` stay cheap
    and offline. On Kaggle it lazily imports ``torch``/``transformers`` and
    fetches the checkpoint.

    Args:
        variant: Model variant (``"vitb16"``, ``"vits16"``, etc.).
        weights: HF hub id or local checkpoint path (e.g.
            ``"facebook/dinov3-vitb16"``).
        input_resolution: Square input resolution the model expects (e.g. 224).
        freeze: Whether to freeze backbone (must be True per AGENTS.md §5.1).

    Returns:
        Tuple ``(model, info)`` on Kaggle.

    Raises:
        RuntimeError: If called outside Kaggle, or if neither ``torch.hub``
            nor ``transformers`` can load the checkpoint on Kaggle.
    """
    if not freeze:
        logger.warning(
            "Backbone freeze disabled — violates AGENTS.md §5.1 frozen backbone invariant."
        )

    if not _is_kaggle():
        raise RuntimeError(
            "DINOv3 checkpoint download is Kaggle-only (no local/CI download per project policy). "
            f"Requested variant={variant} weights={weights}. "
            "Run this on Kaggle 2×T4 or set KAGGLE_KERNEL_RUN_TYPE. "
            "Local/CI intentionally skips model execution (AGENTS.md §33)."
        )

    patch_size = 16 if "16" in variant else 14
    if "b" in variant.lower():
        embed_dim = 768
    elif "s" in variant.lower():
        embed_dim = 384
    elif "l" in variant.lower():
        embed_dim = 1024
    else:
        embed_dim = 768

    # Kaggle path: try torch.hub then HF transformers (lazy imports)
    last_err: str | None = None

    try:
        import torch

        hub_variant = "dinov3_vitb16" if "b16" in variant.lower() else "dinov3_vits16"
        model = torch.hub.load("facebookresearch/dinov3", hub_variant, pretrained=True)
        if freeze:
            for p in model.parameters():
                p.requires_grad = False
        logger.info(f"Loaded DINOv3 via torch.hub: {hub_variant} on Kaggle")
        info = DINOv3LoadInfo(
            variant=variant,
            weight_id=weights,
            is_dummy=False,
            patch_size=patch_size,
            embed_dim=embed_dim,
            input_resolution=input_resolution,
            frozen=freeze,
        )
        return model, info
    except Exception as e:
        last_err = str(e)
        logger.info(f"torch.hub load failed ({last_err}); trying transformers fallback.")

    try:
        from transformers import AutoModel  # type: ignore

        hf_id = weights if weights.startswith("facebook/") else "facebook/dinov3-vits16"
        model2 = AutoModel.from_pretrained(hf_id, trust_remote_code=True)
        try:
            import torch

            if freeze:
                for p in model2.parameters():
                    p.requires_grad = False
        except ImportError:
            pass
        logger.info(f"Loaded DINOv3 via HF transformers: {hf_id} on Kaggle")
        info2 = DINOv3LoadInfo(
            variant=variant,
            weight_id=weights,
            is_dummy=False,
            patch_size=patch_size,
            embed_dim=embed_dim,
            input_resolution=input_resolution,
            frozen=freeze,
        )
        return model2, info2
    except Exception as e2:
        raise RuntimeError(
            f"Failed to load DINOv3 {variant} ({weights}) on Kaggle. "
            f"torch.hub error: {last_err}; transformers error: {e2}"
        ) from e2
