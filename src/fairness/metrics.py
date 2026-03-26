"""Fairness metrics computed on recommendation lists.

All metrics operate on advertiser exposure counts — the number of times
each advertiser appears across all users' recommendation lists.

Metrics:
- Gini coefficient: 0 = perfectly equal, 1 = maximally unequal
- Entropy: higher = more uniform distribution
- Min-max exposure ratio: min(exposure) / max(exposure), 1 = perfect equality
- Top-k concentration: fraction of total exposure captured by top-k advertisers
- Cold-start coverage: fraction of cold-start advertisers with ≥1 recommendation
"""

from __future__ import annotations

import numpy as np


def gini_coefficient(exposure_counts: np.ndarray) -> float:
    """Compute Gini coefficient of advertiser exposure distribution.

    Args:
        exposure_counts: array of shape (n_advertisers,) — impression/exposure
            count per advertiser. Can contain zeros.

    Returns:
        Gini coefficient in [0, 1]. 0 = perfect equality, 1 = maximum inequality.
    """
    counts = np.asarray(exposure_counts, dtype=np.float64).ravel()
    if len(counts) == 0 or counts.sum() == 0:
        return 0.0

    sorted_counts = np.sort(counts)
    n = len(sorted_counts)
    index = np.arange(1, n + 1, dtype=np.float64)

    # Gini = (2 * sum(i * y_i)) / (n * sum(y_i)) - (n + 1) / n
    return float(
        (2.0 * np.sum(index * sorted_counts)) / (n * np.sum(sorted_counts))
        - (n + 1.0) / n
    )


def entropy(exposure_distribution: np.ndarray) -> float:
    """Compute Shannon entropy of exposure distribution.

    Higher entropy = more uniform distribution.
    Maximum entropy = log(n) for n advertisers with equal exposure.

    Args:
        exposure_distribution: array of exposure counts or probabilities.
            Will be normalized to a probability distribution internally.

    Returns:
        Shannon entropy in nats (natural log).
    """
    dist = np.asarray(exposure_distribution, dtype=np.float64).ravel()
    if len(dist) == 0 or dist.sum() == 0:
        return 0.0

    # Normalize to probability distribution
    probs = dist / dist.sum()

    # Filter out zeros to avoid log(0)
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log(probs)))


def min_max_ratio(exposure_counts: np.ndarray) -> float:
    """Compute min/max exposure ratio.

    Args:
        exposure_counts: array of exposure counts per advertiser.

    Returns:
        Ratio in [0, 1]. 1 = perfect equality (all advertisers have same exposure).
        0 = some advertiser has zero exposure while others have positive.
    """
    counts = np.asarray(exposure_counts, dtype=np.float64).ravel()
    if len(counts) == 0:
        return 0.0

    max_val = counts.max()
    if max_val == 0:
        return 1.0  # all zero = trivially equal

    return float(counts.min() / max_val)


def top_k_concentration(exposure_counts: np.ndarray, k: int = 50) -> float:
    """Fraction of total exposure captured by the top-k advertisers.

    Args:
        exposure_counts: array of exposure counts per advertiser.
        k: number of top advertisers to consider.

    Returns:
        Concentration ratio in [0, 1]. Lower = more equitable.
    """
    counts = np.asarray(exposure_counts, dtype=np.float64).ravel()
    total = counts.sum()
    if total == 0:
        return 0.0

    k = min(k, len(counts))
    top_k_sum = np.sort(counts)[-k:].sum()
    return float(top_k_sum / total)


def cold_start_coverage(
    exposure_counts: np.ndarray,
    cold_start_mask: np.ndarray,
) -> float:
    """Fraction of cold-start advertisers that appear in at least one recommendation.

    Args:
        exposure_counts: array of shape (n_advertisers,) — exposure per advertiser.
        cold_start_mask: boolean array of shape (n_advertisers,) — True for
            cold-start advertisers (account_age_days < 7).

    Returns:
        Coverage in [0, 1]. 1 = all cold-start advertisers got at least 1 exposure.
    """
    counts = np.asarray(exposure_counts, dtype=np.float64).ravel()
    mask = np.asarray(cold_start_mask, dtype=bool).ravel()

    if mask.sum() == 0:
        return 1.0  # no cold-start advertisers = trivially covered

    cold_exposed = (counts[mask] > 0).sum()
    return float(cold_exposed / mask.sum())


def compute_exposure_counts(
    recommendation_lists: dict[int, list[int]],
    n_advertisers: int,
) -> np.ndarray:
    """Aggregate exposure counts from per-user recommendation lists.

    Args:
        recommendation_lists: mapping from user_id to list of recommended
            advertiser IDs.
        n_advertisers: total number of advertisers (for array sizing).

    Returns:
        Array of shape (n_advertisers,) with exposure counts.
    """
    counts = np.zeros(n_advertisers, dtype=np.int64)
    for ad_ids in recommendation_lists.values():
        for ad_id in ad_ids:
            if 0 <= ad_id < n_advertisers:
                counts[ad_id] += 1
    return counts


def compute_all_fairness_metrics(
    exposure_counts: np.ndarray,
    cold_start_mask: np.ndarray | None = None,
    top_k: int = 50,
) -> dict[str, float]:
    """Compute all fairness metrics in one call.

    Args:
        exposure_counts: array of exposure counts per advertiser.
        cold_start_mask: optional boolean mask for cold-start advertisers.
        top_k: k for concentration ratio.

    Returns:
        Dictionary with all metric values.
    """
    metrics = {
        "gini": gini_coefficient(exposure_counts),
        "entropy": entropy(exposure_counts),
        "min_max_ratio": min_max_ratio(exposure_counts),
        f"top_{top_k}_concentration": top_k_concentration(exposure_counts, k=top_k),
    }

    if cold_start_mask is not None:
        metrics["cold_start_coverage"] = cold_start_coverage(
            exposure_counts, cold_start_mask
        )

    # Normalized entropy (0-1 scale, 1 = max uniformity)
    n = len(exposure_counts)
    max_entropy = np.log(n) if n > 0 else 1.0
    metrics["normalized_entropy"] = metrics["entropy"] / max_entropy if max_entropy > 0 else 0.0

    return metrics
