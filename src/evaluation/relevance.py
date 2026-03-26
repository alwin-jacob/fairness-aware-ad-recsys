"""Relevance metrics for recommendation evaluation.

Metrics:
- nDCG@K: Normalized Discounted Cumulative Gain
- MAP@K: Mean Average Precision
- Hit Rate@K: fraction of users with at least one relevant item in top-K
- MRR: Mean Reciprocal Rank
"""

from __future__ import annotations

import numpy as np


def dcg_at_k(relevances: np.ndarray, k: int) -> float:
    """Compute DCG@K for a single ranked list of relevance scores."""
    relevances = np.asarray(relevances[:k], dtype=np.float64)
    if len(relevances) == 0:
        return 0.0
    discounts = np.log2(np.arange(2, len(relevances) + 2))
    return float(np.sum(relevances / discounts))


def ndcg_at_k(predicted: np.ndarray, actual: np.ndarray, k: int) -> float:
    """Compute nDCG@K for a single user.

    Args:
        predicted: array of recommended item IDs, ordered by rank.
        actual: array of relevant (ground truth) item IDs.
        k: cutoff.

    Returns:
        nDCG@K in [0, 1].
    """
    actual_set = set(actual.tolist()) if isinstance(actual, np.ndarray) else set(actual)
    predicted = np.asarray(predicted)[:k]

    # Binary relevance: 1 if item is in ground truth, 0 otherwise
    relevances = np.array([1.0 if int(item) in actual_set else 0.0 for item in predicted])

    actual_dcg = dcg_at_k(relevances, k)

    # Ideal: all relevant items at the top
    n_relevant = min(len(actual_set), k)
    ideal_relevances = np.ones(n_relevant)
    ideal_dcg = dcg_at_k(ideal_relevances, k)

    if ideal_dcg == 0:
        return 0.0
    return actual_dcg / ideal_dcg


def map_at_k(predicted: np.ndarray, actual: np.ndarray, k: int) -> float:
    """Compute Average Precision@K for a single user.

    Args:
        predicted: array of recommended item IDs, ordered by rank.
        actual: array of relevant (ground truth) item IDs.
        k: cutoff.

    Returns:
        AP@K in [0, 1].
    """
    actual_set = set(actual.tolist()) if isinstance(actual, np.ndarray) else set(actual)
    predicted = np.asarray(predicted)[:k]

    if not actual_set:
        return 0.0

    hits = 0
    precision_sum = 0.0

    for i, item in enumerate(predicted):
        if int(item) in actual_set:
            hits += 1
            precision_sum += hits / (i + 1)

    return precision_sum / min(len(actual_set), k)


def hit_rate_at_k(predicted: np.ndarray, actual: np.ndarray, k: int) -> float:
    """Compute Hit Rate@K for a single user.

    Returns 1.0 if any relevant item appears in top-K, else 0.0.

    Args:
        predicted: array of recommended item IDs, ordered by rank.
        actual: array of relevant (ground truth) item IDs.
        k: cutoff.

    Returns:
        1.0 or 0.0.
    """
    actual_set = set(actual.tolist()) if isinstance(actual, np.ndarray) else set(actual)
    predicted = np.asarray(predicted)[:k]

    for item in predicted:
        if int(item) in actual_set:
            return 1.0
    return 0.0


def mrr(predicted: np.ndarray, actual: np.ndarray) -> float:
    """Compute Reciprocal Rank for a single user.

    Args:
        predicted: array of recommended item IDs, ordered by rank.
        actual: array of relevant (ground truth) item IDs.

    Returns:
        1/rank of the first relevant item, or 0 if none found.
    """
    actual_set = set(actual.tolist()) if isinstance(actual, np.ndarray) else set(actual)
    predicted = np.asarray(predicted)

    for i, item in enumerate(predicted):
        if int(item) in actual_set:
            return 1.0 / (i + 1)
    return 0.0


def evaluate_relevance(
    recommendation_lists: dict[int, list[int]],
    ground_truth: dict[int, list[int]],
    k_values: list[int] | None = None,
) -> dict[str, float]:
    """Compute all relevance metrics averaged across users.

    Args:
        recommendation_lists: user_id -> list of recommended item IDs (ranked).
        ground_truth: user_id -> list of relevant item IDs.
        k_values: list of K cutoffs to evaluate. Defaults to [5, 10, 20].

    Returns:
        Dict with keys like "ndcg@5", "map@10", "hr@20", "mrr".
    """
    if k_values is None:
        k_values = [5, 10, 20]

    metrics: dict[str, list[float]] = {}
    for k in k_values:
        metrics[f"ndcg@{k}"] = []
        metrics[f"map@{k}"] = []
        metrics[f"hr@{k}"] = []
    metrics["mrr"] = []

    common_users = set(recommendation_lists.keys()) & set(ground_truth.keys())

    for uid in common_users:
        pred = np.array(recommendation_lists[uid])
        actual = np.array(ground_truth[uid])

        if len(actual) == 0:
            continue

        for k in k_values:
            metrics[f"ndcg@{k}"].append(ndcg_at_k(pred, actual, k))
            metrics[f"map@{k}"].append(map_at_k(pred, actual, k))
            metrics[f"hr@{k}"].append(hit_rate_at_k(pred, actual, k))
        metrics["mrr"].append(mrr(pred, actual))

    # Average across users
    result = {}
    for key, values in metrics.items():
        result[key] = float(np.mean(values)) if values else 0.0
    return result
