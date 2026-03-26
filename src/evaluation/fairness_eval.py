"""Fairness evaluation wrapper for the recommendation evaluation context.

Bridges the fairness metrics module with the evaluation runner by computing
exposure counts from recommendation lists and returning all fairness metrics
in a standardized format.
"""

from __future__ import annotations

import numpy as np

from src.fairness.metrics import (
    cold_start_coverage,
    compute_all_fairness_metrics,
    compute_exposure_counts,
    entropy,
    gini_coefficient,
    min_max_ratio,
    top_k_concentration,
)


def evaluate_fairness(
    recommendation_lists: dict[int, list[int]],
    n_advertisers: int,
    cold_start_mask: np.ndarray | None = None,
    top_k: int = 50,
) -> dict[str, float]:
    """Compute all fairness metrics from recommendation lists.

    Args:
        recommendation_lists: user_id -> list of recommended advertiser IDs.
        n_advertisers: total number of advertisers.
        cold_start_mask: boolean array (n_advertisers,) — True for cold-start.
        top_k: k for concentration ratio.

    Returns:
        Dict with keys: gini, entropy, normalized_entropy, min_max_ratio,
        top_{k}_concentration, cold_start_coverage (if mask provided).
    """
    exposure = compute_exposure_counts(recommendation_lists, n_advertisers)
    return compute_all_fairness_metrics(
        exposure, cold_start_mask=cold_start_mask, top_k=top_k
    )


def compute_diversity_improvement(
    baseline_recs: dict[int, list[int]],
    treatment_recs: dict[int, list[int]],
    n_advertisers: int,
) -> dict[str, float]:
    """Compute diversity improvement of treatment over baseline.

    Returns percentage improvement for each fairness metric.
    Positive = treatment is fairer/more diverse.
    """
    baseline_exposure = compute_exposure_counts(baseline_recs, n_advertisers)
    treatment_exposure = compute_exposure_counts(treatment_recs, n_advertisers)

    baseline_gini = gini_coefficient(baseline_exposure)
    treatment_gini = gini_coefficient(treatment_exposure)

    baseline_entropy = entropy(baseline_exposure)
    treatment_entropy = entropy(treatment_exposure)

    baseline_minmax = min_max_ratio(baseline_exposure)
    treatment_minmax = min_max_ratio(treatment_exposure)

    def pct_change(old: float, new: float) -> float:
        if abs(old) < 1e-10:
            return 0.0
        return (new - old) / abs(old) * 100

    return {
        # Gini: lower is better → negative change means improvement
        "gini_reduction_pct": -pct_change(baseline_gini, treatment_gini),
        # Entropy: higher is better → positive change means improvement
        "entropy_increase_pct": pct_change(baseline_entropy, treatment_entropy),
        # MinMax: higher is better → positive change means improvement
        "minmax_increase_pct": pct_change(baseline_minmax, treatment_minmax),
    }
