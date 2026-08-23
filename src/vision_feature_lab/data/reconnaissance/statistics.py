"""Statistical calculations for dataset profiles, class distributions, and image dimensions.

This module computes order statistics, moments, and histogram bins for
per-class image counts, image widths/heights, and aspect ratios. It is used
by :class:`vision_feature_lab.data.reconnaissance.analyzer.DatasetAnalyzer`
to populate :class:`ReconnaissanceProfile` fields and by reporting utilities
to render comparison tables.

Example:
    >>> from vision_feature_lab.data.reconnaissance.statistics import compute_distribution_summary
    >>> summary = compute_distribution_summary([24, 78, 87, 100, 625])
    >>> summary.mean  # doctest: +SKIP
    182.8
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class DistributionSummary:
    """Statistical summary of a numerical metric distribution.

    Attributes:
        count: Number of observations.
        min: Minimum value.
        max: Maximum value.
        mean: Arithmetic mean.
        median: 50th percentile (linearly interpolated).
        std: Sample standard deviation (Bessel's correction; 0 if n==1).
        p25: 25th percentile.
        p75: 75th percentile.
        p90: 90th percentile.
        p95: 95th percentile.
        p99: 99th percentile.
        histogram_bins: List of bin dicts with ``bin_start``, ``bin_end``,
            ``count``, and ``percentage``.
    """

    count: int = 0
    min: float = 0.0
    max: float = 0.0
    mean: float = 0.0
    median: float = 0.0
    std: float = 0.0
    p25: float = 0.0
    p75: float = 0.0
    p90: float = 0.0
    p95: float = 0.0
    p99: float = 0.0
    histogram_bins: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert summary to a JSON-serializable dictionary.

        Returns:
            Dictionary representation produced via :func:`dataclasses.asdict`.
        """
        return asdict(self)


def _percentile(sorted_data: Sequence[float], percentile: float) -> float:
    """Calculate percentile using linear interpolation between closest ranks.

    Args:
        sorted_data: Sorted sequence of numeric values.
        percentile: Desired percentile in ``[0, 100]``.

    Returns:
        Interpolated percentile value. ``0.0`` if input is empty.

    Example:
        >>> _percentile([1, 2, 3, 4], 50)
        2.5
    """
    if not sorted_data:
        return 0.0
    if len(sorted_data) == 1:
        return float(sorted_data[0])

    k = (len(sorted_data) - 1) * (percentile / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return float(sorted_data[int(k)])
    d0 = sorted_data[int(f)] * (c - k)
    d1 = sorted_data[int(c)] * (k - f)
    return float(d0 + d1)


def compute_distribution_summary(
    values: Sequence[float | int],
    num_bins: int = 5,
    round_digits: int = 2,
) -> DistributionSummary:
    """Compute statistical distribution metrics.

    Computes count, min/max, mean, sample std, percentiles (25/50/75/90/95/99),
    and equal-width histogram bins.

    Args:
        values: Sequence of numeric values. ``None`` and ``NaN`` entries are
            ignored and remaining values are coerced to ``float``.
        num_bins: Number of equal-width histogram bins. If ``0`` or range is
            zero, a single bin covering all observations is emitted.
        round_digits: Decimal places to round summary statistics and bin edges.

    Returns:
        :class:`DistributionSummary` populated with computed metrics. Returns
        an empty summary (all zeros) if no valid values remain.

    Example:
        >>> summary = compute_distribution_summary([10, 20, 30], num_bins=2)
        >>> summary.count
        3
        >>> summary.mean
        20.0
    """
    if not values:
        return DistributionSummary()

    clean_vals = sorted(float(v) for v in values if v is not None and not math.isnan(v))
    n = len(clean_vals)
    if n == 0:
        return DistributionSummary()

    min_val = clean_vals[0]
    max_val = clean_vals[-1]
    mean_val = sum(clean_vals) / n

    if n > 1:
        variance = sum((x - mean_val) ** 2 for x in clean_vals) / (n - 1)
        std_val = math.sqrt(variance)
    else:
        std_val = 0.0

    median_val = _percentile(clean_vals, 50.0)
    p25_val = _percentile(clean_vals, 25.0)
    p75_val = _percentile(clean_vals, 75.0)
    p90_val = _percentile(clean_vals, 90.0)
    p95_val = _percentile(clean_vals, 95.0)
    p99_val = _percentile(clean_vals, 99.0)

    # Compute histogram bins
    bins: list[dict[str, Any]] = []
    if num_bins > 0 and max_val > min_val:
        bin_width = (max_val - min_val) / num_bins
        for i in range(num_bins):
            bin_start = min_val + i * bin_width
            bin_end = min_val + (i + 1) * bin_width
            if i == num_bins - 1:
                # Include upper bound
                count = sum(1 for x in clean_vals if bin_start <= x <= bin_end)
            else:
                count = sum(1 for x in clean_vals if bin_start <= x < bin_end)
            bins.append(
                {
                    "bin_start": round(bin_start, round_digits),
                    "bin_end": round(bin_end, round_digits),
                    "count": count,
                    "percentage": round(count / n * 100.0, round_digits),
                }
            )
    elif n > 0:
        bins.append(
            {
                "bin_start": round(min_val, round_digits),
                "bin_end": round(max_val, round_digits),
                "count": n,
                "percentage": 100.0,
            }
        )

    return DistributionSummary(
        count=n,
        min=round(min_val, round_digits),
        max=round(max_val, round_digits),
        mean=round(mean_val, round_digits),
        median=round(median_val, round_digits),
        std=round(std_val, round_digits),
        p25=round(p25_val, round_digits),
        p75=round(p75_val, round_digits),
        p90=round(p90_val, round_digits),
        p95=round(p95_val, round_digits),
        p99=round(p99_val, round_digits),
        histogram_bins=bins,
    )
