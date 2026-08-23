"""Statistical calculations for dataset profiles, class distributions, and image dimensions."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence


@dataclass
class DistributionSummary:
    """Statistical summary of a numerical metric distribution."""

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
    histogram_bins: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _percentile(sorted_data: Sequence[float], percentile: float) -> float:
    """Calculate percentile using linear interpolation between closest ranks."""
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

    Args:
        values: Sequence of numeric values.
        num_bins: Number of histogram bins.
        round_digits: Decimal places to round to.

    Returns:
        DistributionSummary object.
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
    bins: List[Dict[str, Any]] = []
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
            bins.append({
                "bin_start": round(bin_start, round_digits),
                "bin_end": round(bin_end, round_digits),
                "count": count,
                "percentage": round(count / n * 100.0, round_digits),
            })
    elif n > 0:
        bins.append({
            "bin_start": round(min_val, round_digits),
            "bin_end": round(max_val, round_digits),
            "count": n,
            "percentage": 100.0,
        })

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
