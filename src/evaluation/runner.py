"""Orchestrates the full evaluation suite and produces results table.

Evaluates all models (Random, Popularity, VanillaMF, ALS+cvxpy) on:
- Relevance: nDCG@K, MAP@K, Hit Rate@K, MRR
- Fairness: Gini, Entropy, MinMax ratio
- A/B testing: control (Popularity) vs treatment (ALS+cvxpy)

Outputs a formatted comparison table.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from tqdm import tqdm

from src.evaluation.ab_testing import format_ab_results, run_ab_test
from src.evaluation.fairness_eval import compute_diversity_improvement, evaluate_fairness
from src.evaluation.relevance import evaluate_relevance
from src.models.baselines import BaseRecommender


def _build_ground_truth(
    test_data: pl.DataFrame,
) -> dict[int, list[int]]:
    """Build ground truth: user_id -> list of clicked advertiser IDs."""
    clicks = test_data.filter(pl.col("clicked") == 1)
    gt: dict[int, list[int]] = {}
    for row in clicks.select("user_id", "advertiser_id").iter_rows():
        uid, aid = int(row[0]), int(row[1])
        gt.setdefault(uid, []).append(aid)
    return gt


def _generate_recommendations(
    model: BaseRecommender,
    user_ids: list[int],
    k: int,
) -> dict[int, list[int]]:
    """Generate top-k recommendations for a list of users."""
    recs = {}
    for uid in tqdm(user_ids, desc="Recommending", leave=False):
        recs[uid] = model.recommend(uid, k)
    return recs


def _collect_per_user_metrics(
    recommendation_lists: dict[int, list[int]],
    ground_truth: dict[int, list[int]],
    k: int,
) -> dict[str, np.ndarray]:
    """Collect per-user metric arrays for A/B testing.

    Returns dict mapping metric_name -> array of per-user values.
    """
    from src.evaluation.relevance import hit_rate_at_k, map_at_k, mrr, ndcg_at_k

    common_users = sorted(set(recommendation_lists.keys()) & set(ground_truth.keys()))

    ndcg_vals = []
    map_vals = []
    hr_vals = []
    mrr_vals = []

    for uid in common_users:
        pred = np.array(recommendation_lists[uid])
        actual = np.array(ground_truth[uid])
        if len(actual) == 0:
            continue
        ndcg_vals.append(ndcg_at_k(pred, actual, k))
        map_vals.append(map_at_k(pred, actual, k))
        hr_vals.append(hit_rate_at_k(pred, actual, k))
        mrr_vals.append(mrr(pred, actual))

    return {
        f"ndcg@{k}": np.array(ndcg_vals),
        f"map@{k}": np.array(map_vals),
        f"hr@{k}": np.array(hr_vals),
        "mrr": np.array(mrr_vals),
    }


def evaluate_single_model(
    model: BaseRecommender,
    test_data: pl.DataFrame,
    ground_truth: dict[int, list[int]],
    eval_user_ids: list[int],
    k_values: list[int],
    n_advertisers: int,
    cold_start_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Evaluate a single model on all metrics.

    Returns flat dict with all metric values.
    """
    max_k = max(k_values)
    recs = _generate_recommendations(model, eval_user_ids, max_k)

    # Relevance metrics
    relevance = evaluate_relevance(recs, ground_truth, k_values=k_values)

    # Fairness metrics
    fairness = evaluate_fairness(
        recs, n_advertisers, cold_start_mask=cold_start_mask
    )

    result = {}
    result.update(relevance)
    result.update(fairness)
    return result


def run_full_evaluation(
    models: dict[str, BaseRecommender],
    test_data: pl.DataFrame,
    k_values: list[int] | None = None,
    primary_k: int = 10,
    n_eval_users: int = 1000,
    n_advertisers: int = 5000,
    cold_start_mask: np.ndarray | None = None,
    control_name: str = "Popularity",
    treatment_name: str = "ALS+cvxpy",
    ab_significance: float = 0.05,
    seed: int = 42,
) -> pd.DataFrame:
    """Run all metrics for all models and produce a results table.

    Args:
        models: dict mapping model name to fitted BaseRecommender.
        test_data: test interactions DataFrame.
        k_values: list of K cutoffs.
        primary_k: headline K value (for table display).
        n_eval_users: number of users to evaluate on.
        n_advertisers: total number of advertisers.
        cold_start_mask: boolean array for cold-start advertisers.
        control_name: name of control model for A/B test.
        treatment_name: name of treatment model for A/B test.
        ab_significance: alpha for A/B testing.
        seed: random seed for user sampling.

    Returns:
        pd.DataFrame with one row per model, columns for each metric.
    """
    if k_values is None:
        k_values = [5, 10, 20]

    rng = np.random.default_rng(seed)

    # Build ground truth
    ground_truth = _build_ground_truth(test_data)
    active_users = list(ground_truth.keys())

    n_eval = min(n_eval_users, len(active_users))
    eval_user_ids = sorted(
        rng.choice(active_users, size=n_eval, replace=False).tolist()
    )

    print(f"Evaluating {len(models)} models on {n_eval} users")
    print(f"K values: {k_values}, Primary K: {primary_k}")
    print()

    # Evaluate each model
    all_results: dict[str, dict[str, float]] = {}
    all_recs: dict[str, dict[int, list[int]]] = {}

    for model_name, model in models.items():
        print(f"  Evaluating {model_name}...")
        max_k = max(k_values)
        recs = _generate_recommendations(model, eval_user_ids, max_k)
        all_recs[model_name] = recs

        relevance = evaluate_relevance(recs, ground_truth, k_values=k_values)
        fairness = evaluate_fairness(
            recs, n_advertisers, cold_start_mask=cold_start_mask
        )

        metrics = {}
        metrics.update(relevance)
        metrics.update(fairness)
        all_results[model_name] = metrics

    # Build results table
    k = primary_k
    table_rows = []
    for model_name in models.keys():
        m = all_results[model_name]
        row = {
            "Model": model_name,
            f"nDCG@{k}": m.get(f"ndcg@{k}", 0.0),
            f"MAP@{k}": m.get(f"map@{k}", 0.0),
            f"HR@{k}": m.get(f"hr@{k}", 0.0),
            "MRR": m.get("mrr", 0.0),
            "Gini": m.get("gini", 0.0),
            "Entropy": m.get("entropy", 0.0),
            "MinMax": m.get("min_max_ratio", 0.0),
        }
        table_rows.append(row)

    results_df = pd.DataFrame(table_rows)

    # Print formatted table
    print("\n" + "=" * 90)
    print("EVALUATION RESULTS")
    print("=" * 90)
    print(format_results_table(results_df, k))

    # A/B testing
    if control_name in all_recs and treatment_name in all_recs:
        print(f"\n{'=' * 90}")
        print(f"A/B TEST: {control_name} (control) vs {treatment_name} (treatment)")
        print("=" * 90)

        control_per_user = _collect_per_user_metrics(
            all_recs[control_name], ground_truth, k
        )
        treatment_per_user = _collect_per_user_metrics(
            all_recs[treatment_name], ground_truth, k
        )

        ab_results = run_ab_test(
            control_per_user, treatment_per_user,
            significance_level=ab_significance,
        )
        print(format_ab_results(ab_results, significance_level=ab_significance))

        # Diversity improvement
        diversity = compute_diversity_improvement(
            all_recs[control_name],
            all_recs[treatment_name],
            n_advertisers,
        )
        print(f"\nDiversity improvement ({treatment_name} vs {control_name}):")
        for metric_name, value in diversity.items():
            print(f"  {metric_name}: {value:+.1f}%")

    return results_df


def format_results_table(results_df: pd.DataFrame, k: int) -> str:
    """Format the results DataFrame as a readable table."""
    lines = []
    header = (
        f"{'Model':<15} {f'nDCG@{k}':>8} {f'MAP@{k}':>8} {f'HR@{k}':>8} "
        f"{'MRR':>8} {'Gini':>8} {'Entropy':>8} {'MinMax':>8}"
    )
    lines.append(header)
    lines.append("-" * len(header))

    for _, row in results_df.iterrows():
        lines.append(
            f"{row['Model']:<15} "
            f"{row[f'nDCG@{k}']:>8.4f} "
            f"{row[f'MAP@{k}']:>8.4f} "
            f"{row[f'HR@{k}']:>8.4f} "
            f"{row['MRR']:>8.4f} "
            f"{row['Gini']:>8.4f} "
            f"{row['Entropy']:>8.4f} "
            f"{row['MinMax']:>8.4f}"
        )

    lines.append("-" * len(header))
    return "\n".join(lines)
