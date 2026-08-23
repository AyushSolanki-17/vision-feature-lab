"""Representation extraction and reconnaissance for DINOv3 ViT-B/16.

This module implements tasks 3.4-3.9:

* Enumerates candidate representations (CLS, patch tokens, register tokens,
  intermediate layers).
* Extracts tensors from a model (real or :class:`DummyDINOv3`) via a uniform
  dict interface or forward hooks.
* Computes per-representation shape/dtype/device/statistics (mean, std, NaN/Inf).
* Compares candidates to inform the representation selection decision.

The frozen backbone is never mutated; extraction is read-only.

Example:
    >>> from vision_feature_lab.models import load_dinov3, inspect_representations
    >>> model, info = load_dinov3(variant="vitb16", force_dummy=True)  # doctest: +SKIP
    >>> import numpy as np
    >>> dummy_batch = np.zeros((2, 3, 224, 224), dtype="float32")  # doctest: +SKIP
    >>> profiles = inspect_representations(model, dummy_batch)  # doctest: +SKIP
    >>> profiles[0].name  # doctest: +SKIP
    'cls'
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

from vision_feature_lab.utils.logging import get_logger

logger = get_logger("models.representations")


class RepresentationType(str, Enum):
    """Enumeration of candidate representation sources in a ViT.

    Attributes:
        CLS: Final-layer CLS token (global representation).
        PATCH_TOKENS: Final-layer patch tokens.
        REGISTER_TOKENS: Final-layer register/storage tokens.
        ALL_TOKENS: Concatenated CLS + registers + patches.
        INTERMEDIATE_PATCH: Patch tokens from an intermediate transformer block.
    """

    CLS = "cls"
    PATCH_TOKENS = "patch_tokens"
    REGISTER_TOKENS = "register_tokens"
    ALL_TOKENS = "all_tokens"
    INTERMEDIATE_PATCH = "intermediate_patch"


@dataclass
class RepresentationConfig:
    """Configuration for which representations to extract and evaluate.

    Attributes:
        variant: Model variant string (e.g. ``"vitb16"``).
        input_resolution: Square input resolution.
        intermediate_layers: List of intermediate block indices to profile
            (e.g. ``[3, 7, 11]`` for early/mid/final).
        include_cls: Whether to include CLS token.
        include_patch: Whether to include final patch tokens.
        include_register: Whether to include register tokens.
        include_all: Whether to include concatenated all-tokens.
        normalize: Optional normalization applied before SAE training
            (``"none"``, ``"l2"``, ``"layernorm"``).
    """

    variant: str = "vitb16"
    input_resolution: int = 224
    intermediate_layers: list[int] = field(default_factory=lambda: [3, 7, 11])
    include_cls: bool = True
    include_patch: bool = True
    include_register: bool = True
    include_all: bool = False
    normalize: str = "none"


@dataclass
class RepresentationProfile:
    """Diagnostic profile for a single representation tensor.

    Attributes:
        name: Representation name (e.g. ``"cls"``, ``"layer_7_patch"``).
        rep_type: Categorical :class:`RepresentationType`.
        layer: Optional layer index for intermediate representations.
        shape: Tensor shape as tuple (e.g. ``(2, 196, 768)``).
        dtype: String dtype (e.g. ``"float32"``).
        device: String device (e.g. ``"cpu"``, ``"cuda:0"``, ``"numpy"``).
        numel: Total number of elements (product of shape).
        mean: Mean value across all elements.
        std: Standard deviation.
        min_val: Minimum value.
        max_val: Maximum value.
        has_nan: Whether any NaN values were detected.
        has_inf: Whether any Inf values were detected.
        sparsity_mean_abs: Mean absolute value (proxy for sparsity assessment).
    """

    name: str
    rep_type: RepresentationType
    layer: int | None = None
    shape: tuple[int, ...] = ()
    dtype: str = "unknown"
    device: str = "unknown"
    numel: int = 0
    mean: float = 0.0
    std: float = 0.0
    min_val: float = 0.0
    max_val: float = 0.0
    has_nan: bool = False
    has_inf: bool = False
    sparsity_mean_abs: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-serializable dict representation.

        Returns:
            Dictionary with all profile fields. ``rep_type`` is stringified.
        """
        d = asdict(self)
        d["rep_type"] = (
            self.rep_type.value if isinstance(self.rep_type, Enum) else str(self.rep_type)
        )
        d["shape"] = list(self.shape)
        return d


def _tensor_stats(
    tensor: Any,
) -> tuple[float, float, float, float, bool, bool, float, str, str, int, tuple[int, ...]]:
    """Compute statistics for a tensor without assuming torch/numpy availability.

    Args:
        tensor: PyTorch tensor, NumPy array, or array-like.

    Returns:
        Tuple of ``(mean, std, min, max, has_nan, has_inf, mean_abs, dtype,
        device, numel, shape)``.
    """
    shape: tuple[int, ...] = ()
    dtype = "unknown"
    device = "unknown"
    try:
        shape = tuple(tensor.shape)  # type: ignore
    except Exception:
        shape = ()

    # Try torch path
    try:
        import torch

        if isinstance(tensor, torch.Tensor):
            dtype = str(tensor.dtype).replace("torch.", "")
            device = str(tensor.device)
            numel = tensor.numel()
            # Use float32 for stats
            flat = tensor.detach().float().flatten()
            has_nan = bool(torch.isnan(flat).any().item())
            has_inf = bool(torch.isinf(flat).any().item())
            # Mask out nan/inf for mean/std
            clean = flat[~(torch.isnan(flat) | torch.isinf(flat))]
            if clean.numel() == 0:
                return (
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    has_nan,
                    has_inf,
                    0.0,
                    dtype,
                    device,
                    numel,
                    shape,
                )
            mean = float(clean.mean().item())
            std = float(clean.std().item()) if clean.numel() > 1 else 0.0
            mn = float(clean.min().item())
            mx = float(clean.max().item())
            mean_abs = float(clean.abs().mean().item())
            return (
                mean,
                std,
                mn,
                mx,
                has_nan,
                has_inf,
                mean_abs,
                dtype,
                device,
                numel,
                shape,
            )
    except ImportError:
        pass

    # Numpy path
    try:
        import numpy as np

        if isinstance(tensor, np.ndarray):
            dtype = str(tensor.dtype)
            device = "numpy"
            numel = int(tensor.size)
            flat = tensor.astype("float64").ravel()
            has_nan = bool(np.isnan(flat).any())
            has_inf = bool(np.isinf(flat).any())
            clean = flat[~(np.isnan(flat) | np.isinf(flat))]
            if clean.size == 0:
                return (
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    has_nan,
                    has_inf,
                    0.0,
                    dtype,
                    device,
                    numel,
                    shape,
                )
            mean = float(np.mean(clean))
            std = float(np.std(clean, ddof=1)) if clean.size > 1 else 0.0
            mn = float(np.min(clean))
            mx = float(np.max(clean))
            mean_abs = float(np.mean(np.abs(clean)))
            return (
                mean,
                std,
                mn,
                mx,
                has_nan,
                has_inf,
                mean_abs,
                dtype,
                device,
                numel,
                shape,
            )
    except ImportError:
        pass

    # Fallback for python lists / scalars
    try:
        import math

        # Flatten iteratively
        flat_list: list[float] = []
        stack: list[Any] = [tensor]
        while stack:
            cur = stack.pop()
            if isinstance(cur, (list, tuple)):
                stack.extend(cur)
            else:
                try:
                    flat_list.append(float(cur))
                except Exception:
                    continue
        if not flat_list:
            return 0.0, 0.0, 0.0, 0.0, False, False, 0.0, dtype, device, 0, shape
        n = len(flat_list)
        mn = min(flat_list)
        mx = max(flat_list)
        mean = sum(flat_list) / n
        var = sum((x - mean) ** 2 for x in flat_list) / max(1, n - 1)
        std2 = math.sqrt(var) if n > 1 else 0.0
        has_nan2 = any(math.isnan(x) for x in flat_list)
        has_inf2 = any(math.isinf(x) for x in flat_list)
        mean_abs2 = sum(abs(x) for x in flat_list) / n
        return (
            mean,
            std2,
            mn,
            mx,
            has_nan2,
            has_inf2,
            mean_abs2,
            dtype,
            device,
            n,
            shape,
        )
    except Exception:
        return 0.0, 0.0, 0.0, 0.0, False, False, 0.0, dtype, device, 0, shape


def representation_stats(name: str, tensor: Any, layer: int | None = None) -> RepresentationProfile:
    """Compute a :class:`RepresentationProfile` for a single tensor.

    Args:
        name: Representation name (e.g. ``"cls"``, ``"patch_tokens"``,
            ``"layer_7_patch"``).
        tensor: Tensor/array of activations.
        layer: Optional layer index for intermediate representations.

    Returns:
        :class:`RepresentationProfile` with shape, dtype, and statistics.

    Example:
        >>> import numpy as np
        >>> t = np.random.randn(2, 196, 768).astype("float32")
        >>> p = representation_stats("patch_tokens", t)
        >>> p.shape
        (2, 196, 768)
    """
    # Infer type
    if name == "cls":
        rtype = RepresentationType.CLS
    elif name == "patch_tokens":
        rtype = RepresentationType.PATCH_TOKENS
    elif name == "register_tokens":
        rtype = RepresentationType.REGISTER_TOKENS
    elif name == "all_tokens":
        rtype = RepresentationType.ALL_TOKENS
    elif name.startswith("layer_"):
        rtype = RepresentationType.INTERMEDIATE_PATCH
    else:
        rtype = RepresentationType.PATCH_TOKENS

    mean, std, mn, mx, has_nan, has_inf, mean_abs, dtype, device, numel, shape = _tensor_stats(
        tensor
    )
    return RepresentationProfile(
        name=name,
        rep_type=rtype,
        layer=layer,
        shape=shape,
        dtype=dtype,
        device=device,
        numel=numel,
        mean=mean,
        std=std,
        min_val=mn,
        max_val=mx,
        has_nan=has_nan,
        has_inf=has_inf,
        sparsity_mean_abs=mean_abs,
    )


def extract_representations(
    model: Any, batch: Any, config: RepresentationConfig | None = None
) -> dict[str, Any]:
    """Extract candidate representation tensors from a model forward.

    This function provides a uniform interface over both the real DINOv3 model
    (which may require hooks for intermediate layers) and the dummy model
    (which returns a dict directly). When the model is callable and returns a
    dict, that dict is used directly; otherwise a single forward is attempted
    and tensors are collected via attribute inspection.

    Args:
        model: DINOv3 model or :class:`DummyDINOv3`. Must be callable with
            ``batch`` as argument.
        batch: Input batch tensor/array of shape ``(B, C, H, W)``.
        config: Optional :class:`RepresentationConfig` controlling which
            tensors to retain. If ``None``, all available tensors are returned.

    Returns:
        Dictionary mapping representation names to tensors. At minimum
        contains ``cls`` and ``patch_tokens`` when available.

    Example:
        >>> from vision_feature_lab.models.loader import DummyDINOv3
        >>> import numpy as np
        >>> model = DummyDINOv3()  # doctest: +SKIP
        >>> batch = np.zeros((1, 3, 224, 224), dtype="float32")  # doctest: +SKIP
        >>> reps = extract_representations(model, batch)  # doctest: +SKIP
        >>> "cls" in reps  # doctest: +SKIP
        True
    """
    config = config or RepresentationConfig()

    # Dummy/real unified: call model and inspect returned dict
    try:
        out = model(batch)  # type: ignore
    except Exception as e:
        logger.warning(f"Model forward failed: {e}")
        return {}

    if not isinstance(out, dict):
        # If model returns a tuple or tensor, wrap
        logger.warning(f"Model forward returned non-dict type {type(out)}; wrapping as all_tokens.")
        return {"all_tokens": out}

    # Filter per config
    filtered: dict[str, Any] = {}
    for k, v in out.items():
        if k == "cls" and not config.include_cls:
            continue
        if k == "patch_tokens" and not config.include_patch:
            continue
        if k == "register_tokens" and not config.include_register:
            continue
        if k == "all_tokens" and not config.include_all:
            continue
        if k.startswith("layer_"):
            # Check if layer index is wanted
            try:
                lid = int(k.split("_")[1])
                if lid not in config.intermediate_layers:
                    continue
            except Exception:
                pass
        filtered[k] = v

    return filtered


def inspect_representations(
    model: Any, batch: Any, config: RepresentationConfig | None = None
) -> list[RepresentationProfile]:
    """Run extraction and compute diagnostic profiles for all candidates.

    Args:
        model: DINOv3 model or :class:`DummyDINOv3`.
        batch: Input batch ``(B, C, H, W)``.
        config: Optional :class:`RepresentationConfig`.

    Returns:
        List of :class:`RepresentationProfile` objects, one per extracted
        representation, sorted with CLS first, then patch, then registers,
        then intermediate layers in increasing order.

    Example:
        >>> profiles = inspect_representations(model, batch)  # doctest: +SKIP
        >>> for p in profiles:  # doctest: +SKIP
        ...     print(p.name, p.shape, f"mean={p.mean:.3f}")
    """
    config = config or RepresentationConfig()
    reps = extract_representations(model, batch, config=config)
    profiles: list[RepresentationProfile] = []
    for name, tensor in reps.items():
        layer = None
        if name.startswith("layer_"):
            try:
                layer = int(name.split("_")[1])
            except Exception:
                pass
        prof = representation_stats(name, tensor, layer=layer)
        profiles.append(prof)

    # Sort: cls -> patch -> register -> all -> layers ascending
    def sort_key(p: RepresentationProfile) -> tuple[int, int]:
        order = {"cls": 0, "patch_tokens": 1, "register_tokens": 2, "all_tokens": 3}
        if p.name in order:
            return (order[p.name], -1)
        if p.name.startswith("layer_"):
            return (10, p.layer if p.layer is not None else 999)
        return (99, 0)

    profiles.sort(key=sort_key)
    return profiles


def compare_representations(
    profiles: Sequence[RepresentationProfile],
) -> dict[str, Any]:
    """Compare representation profiles and recommend a candidate for SAE training.

    Produces a summary dict similar to the reconnaissance comparison table but
    specialized for representation choice. Ordering and scoring consider shape,
    std (information content), and absence of NaN/Inf.

    Args:
        profiles: Sequence of :class:`RepresentationProfile` objects.

    Returns:
        Dictionary with keys:
        ``comparison_rows`` (list of per-representation dicts),
        ``recommended`` (name of recommended representation and rationale),
        ``all_profiles`` (list of profile dicts).

    Example:
        >>> summary = compare_representations(profiles)  # doctest: +SKIP
        >>> summary["recommended"]["name"]  # doctest: +SKIP
        'patch_tokens'
    """
    rows: list[dict[str, Any]] = []
    for p in profiles:
        rows.append(
            {
                "name": p.name,
                "type": p.rep_type.value,
                "shape": list(p.shape),
                "dtype": p.dtype,
                "device": p.device,
                "numel_per_sample": p.numel // max(1, p.shape[0]) if p.shape else p.numel,
                "mean": round(p.mean, 4),
                "std": round(p.std, 4),
                "min": round(p.min_val, 4),
                "max": round(p.max_val, 4),
                "has_nan": p.has_nan,
                "has_inf": p.has_inf,
                "sparsity_mean_abs": round(p.sparsity_mean_abs, 4),
                "layer": p.layer,
            }
        )

    # Simple heuristic recommendation
    # Prefer patch_tokens for Experiment 001: rich spatial structure, moderate
    # dimensionality (196*768 per image would be per-patch; CLS is single token).
    recommended = {"name": None, "rationale": ""}
    # Score valid candidates (no NaN/Inf, non-zero std)
    valid = [p for p in profiles if not p.has_nan and not p.has_inf and p.std > 0]
    if valid:
        # Prefer patch_tokens if present; else first valid with highest std
        patch_cands = [p for p in valid if p.name == "patch_tokens"]
        if patch_cands:
            recommended = {
                "name": "patch_tokens",
                "rationale": "Patch tokens provide dense spatial representations (196 tokens/image) with rich visual structure for SAE discovery. Recommended for Experiment 001 per representation reconnaissance.",
                "layer": None,
            }
        else:
            best = max(valid, key=lambda p: p.std)
            recommended = {
                "name": best.name,
                "rationale": f"Selected highest-std valid representation ({best.name}, std={best.std:.4f}) among non-NaN candidates.",
                "layer": best.layer,
            }
    else:
        recommended = {
            "name": None,
            "rationale": "No valid representation candidates (all have NaN/Inf or zero variance).",
        }

    return {
        "comparison_rows": rows,
        "recommended": recommended,
        "all_profiles": [p.to_dict() for p in profiles],
    }
