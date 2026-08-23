"""DINOv3 ViT-B/16 model loader — dummy-only policy for local/CI.

This module enforces a **no-download policy** for local development and CI.
Real DINOv3 weights (≈300 MB–1 GB per variant) are intentionally never fetched
on developer machines or GitHub Actions; they are reserved for the Kaggle
2×T4 environment where the research notebook handles authenticated, cached
downloads.

Design rationale:

* **Cost & bandwidth:** ViT-B/16 checkpoints are huge; local/CI fetches waste
  time, disk, and network on every runner.
* **Determinism:** CI must remain fast, hermetic, and offline-friendly.
* **Reproducibility:** :class:`DummyDINOv3` mimics exact tensor shapes
  (``(B,1,768)`` CLS, ``(B,196,768)`` patches, ``(B,4,768)`` registers) so that
  shape, statistics, and decision-record tests pass without GPU.

Real-weight loading, when needed, will be implemented as a separate
``kaggle/`` entry point that is never invoked by ``pytest`` or ``ci.yml``.

Example:
    >>> from vision_feature_lab.models.loader import load_dinov3
    >>> model, info = load_dinov3(variant="vitb16")
    >>> info.is_dummy
    True
    >>> out = model(dummy_batch)  # doctest: +SKIP
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from vision_feature_lab.utils.logging import get_logger

logger = get_logger("models.loader")


@dataclass
class DINOv3LoadInfo:
    """Provenance record for a DINOv3 backbone load attempt.

    Attributes:
        variant: Short variant name (e.g. ``"vitb16"``).
        weight_id: Exact weight identifier string. Always ``"dummy"`` under
            the no-download policy; real ids are only used on Kaggle.
        is_dummy: Whether the dummy fallback model was used. Always ``True``
            locally/CI.
        patch_size: Patch size in pixels (16 for ViT-B/16).
        embed_dim: Token embedding dimension (768 for ViT-B, 384 for ViT-S).
        num_register_tokens: Number of register/storage tokens (typically 4).
        input_resolution: Assumed square input resolution (e.g. 224).
        frozen: Whether all parameters were frozen (always ``True`` per
            AGENTS.md §5.1).
        load_error: Optional human-readable note. ``None`` when dummy is used
            intentionally (not an error fallback).
    """

    variant: str
    weight_id: str
    is_dummy: bool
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


class DummyDINOv3:
    """Lightweight dummy ViT-B/16 model for offline/CI environments.

    Mimics the public interface of a real DINOv3 ViT: callable forward that
    accepts a ``(B, C, H, W)`` tensor and returns a dict of representation
    tensors with correct shapes for ViT-B/16 @ 224px:

    * ``cls``: ``(B, 1, 768)``
    * ``patch_tokens``: ``(B, 196, 768)``
    * ``register_tokens``: ``(B, 4, 768)``
    * ``all_tokens``: ``(B, 201, 768)`` (CLS + registers + patches)
    * Intermediate layer outputs: ``layer_{i}_patch`` for ``i`` in
      ``[0, 11]`` (12 layers for ViT-B).

    No actual attention is computed; tensors are deterministic random normals
    seeded from the input batch size so that repeated calls are stable but
    not constant. Only NumPy is required (PyTorch path is optional).

    Attributes:
        embed_dim: Token embedding dimension.
        patch_size: Patch size in pixels.
        num_patches: Number of patch tokens (``(224/16)^2 = 196``).
        num_register_tokens: Number of register tokens.
        num_layers: Number of transformer blocks.
    """

    def __init__(
        self,
        embed_dim: int = 768,
        patch_size: int = 16,
        input_resolution: int = 224,
        num_register_tokens: int = 4,
        num_layers: int = 12,
    ) -> None:
        """Initialize dummy model.

        Args:
            embed_dim: Embedding dimension (768 for ViT-B).
            patch_size: Patch size (16).
            input_resolution: Square input resolution (224).
            num_register_tokens: Number of register tokens (4).
            num_layers: Number of transformer layers (12 for ViT-B).
        """
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.input_resolution = input_resolution
        self.num_register_tokens = num_register_tokens
        self.num_layers = num_layers
        self.num_patches = (input_resolution // patch_size) ** 2  # 196

    def __call__(self, x: Any) -> dict[str, Any]:
        """Forward pass returning dummy representation tensors.

        Args:
            x: Input tensor or array-like with shape ``(B, C, H, W)``. If a
                real PyTorch tensor is passed, shapes adapt to ``B``.

        Returns:
            Dictionary mapping representation names to NumPy arrays (or
            PyTorch tensors if torch is available). Keys include ``cls``,
            ``patch_tokens``, ``register_tokens``, ``all_tokens``, and
            ``layer_{i}_patch`` for each transformer block.
        """
        # Optional PyTorch fast path (no download, just tensor math)
        try:
            import torch

            if isinstance(x, torch.Tensor):
                b = x.shape[0]
                device = x.device
                g = torch.Generator(device=device)
                g.manual_seed(42 + b * 1000)
                base = torch.randn(b, self.num_patches, self.embed_dim, generator=g, device=device)
                cls = torch.randn(b, 1, self.embed_dim, generator=g, device=device) * 0.5
                regs = (
                    torch.randn(
                        b,
                        self.num_register_tokens,
                        self.embed_dim,
                        generator=g,
                        device=device,
                    )
                    * 0.3
                )
                all_tok = torch.cat([cls, regs, base], dim=1)
                out: dict[str, Any] = {
                    "cls": cls,
                    "patch_tokens": base,
                    "register_tokens": regs,
                    "all_tokens": all_tok,
                }
                for i in range(self.num_layers):
                    g.manual_seed(100 + i * 7 + b)
                    out[f"layer_{i}_patch"] = torch.randn(
                        b, self.num_patches, self.embed_dim, generator=g, device=device
                    )
                return out
        except ImportError:
            pass

        # NumPy path (default for CI/local)
        try:
            import numpy as np

            if hasattr(x, "shape"):
                b = int(x.shape[0])
            else:
                b = 1
            rng = np.random.default_rng(42 + b * 1000)
            base = rng.standard_normal((b, self.num_patches, self.embed_dim)).astype("float32")
            cls = (rng.standard_normal((b, 1, self.embed_dim)).astype("float32")) * 0.5
            regs = (
                rng.standard_normal((b, self.num_register_tokens, self.embed_dim)).astype("float32")
            ) * 0.3
            import numpy as np2

            all_tok = np2.concatenate([cls, regs, base], axis=1)
            out2: dict[str, Any] = {
                "cls": cls,
                "patch_tokens": base,
                "register_tokens": regs,
                "all_tokens": all_tok,
            }
            for i in range(self.num_layers):
                rng2 = np.random.default_rng(100 + i * 7 + b)
                out2[f"layer_{i}_patch"] = rng2.standard_normal(
                    (b, self.num_patches, self.embed_dim)
                ).astype("float32")
            return out2
        except ImportError:
            # Last resort: pure python shape descriptors (for minimal env)
            b = 1 if not hasattr(x, "__len__") else len(x)  # type: ignore
            return {
                "cls": f"dummy-shape-({b},1,{self.embed_dim})",
                "patch_tokens": f"dummy-shape-({b},{self.num_patches},{self.embed_dim})",
                "register_tokens": f"dummy-shape-({b},{self.num_register_tokens},{self.embed_dim})",
            }

    def freeze(self) -> None:
        """No-op freeze for dummy model (compat with real model API).

        Provided so that training code that calls ``model.freeze()`` does not
        branch on dummy vs real.
        """
        pass


def load_dinov3(
    variant: str = "vitb16",
    weights: str = "dummy",
    input_resolution: int = 224,
    force_dummy: bool = True,
    freeze: bool = True,
) -> tuple[Any, DINOv3LoadInfo]:
    """Load a DINOv3 ViT backbone — dummy-only (no download).

    Under the no-download policy this function **always** returns
    :class:`DummyDINOv3` and never accesses the network or filesystem for
    checkpoints. The signature retains ``weights`` / ``force_dummy`` for
    API compatibility with the future Kaggle loader, but they are ignored
    locally (a warning is emitted if a real weight id is requested).

    Args:
        variant: Model variant string (``"vitb16"``, ``"vits16"``, etc.).
        weights: Weight identifier. Ignored locally; any value other than
            ``"dummy"`` triggers an info log. Real ids (e.g.
            ``"facebook/dinov3-vitb16"``) are only honored on Kaggle.
        input_resolution: Square input resolution the model expects (e.g. 224).
        force_dummy: Ignored (always ``True`` locally). Kept for compatibility.
        freeze: Whether backbone would be frozen (always ``True`` per
            AGENTS.md §5.1). A warning is emitted if ``False``.

    Returns:
        Tuple of ``(model, load_info)`` where ``model`` is a
        :class:`DummyDINOv3` and ``load_info`` is a :class:`DINOv3LoadInfo`
        with ``is_dummy=True`` and ``weight_id="dummy"``.

    Example:
        >>> model, info = load_dinov3(variant="vitb16")
        >>> info.variant
        'vitb16'
        >>> info.is_dummy
        True
    """
    if not freeze:
        logger.warning(
            "Backbone freeze disabled — violates AGENTS.md §5.1 frozen backbone invariant for Experiment 001."
        )

    if weights != "dummy":
        logger.info(
            f"Requested weights '{weights}' ignored under no-download policy (local/CI). "
            "Returning DummyDINOv3. Real download is Kaggle-only."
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

    dummy = DummyDINOv3(
        embed_dim=embed_dim, patch_size=patch_size, input_resolution=input_resolution
    )
    info = DINOv3LoadInfo(
        variant=variant,
        weight_id="dummy",
        is_dummy=True,
        patch_size=patch_size,
        embed_dim=embed_dim,
        input_resolution=input_resolution,
        frozen=True,
        load_error=None,
    )
    logger.info(f"Using DummyDINOv3 for variant={variant} (no-download policy, dummy-only).")
    return dummy, info
