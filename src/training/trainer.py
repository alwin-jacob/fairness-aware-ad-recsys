"""Training orchestration for Phase 1 and Phase 2 models.

Phase 1 (ALS):
- Alternating optimization (not gradient descent)
- Post-hoc cvxpy fairness applied after training
- Evaluation after each ALS iteration

Phase 2 (DCNv3 + LightGCN):
- Mini-batch gradient descent with Adam
- Combined loss: Tri-BCE + lambda * exposure_fairness_loss
- LightGCN trained separately, scores fused at inference
- Early stopping on validation nDCG@10
- Checkpoint best model (to be built in Phase 2)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import torch

from src.data.schema import (
    ALSModelConfig,
    EvaluationConfig,
    FairnessConfig,
    Phase1Config,
    TrainingConfig,
)
from src.fairness.cvxpy_constraints import (
    create_uniform_target,
    extract_top_k_from_allocation,
    fair_rerank,
    fair_rerank_batch,
)
from src.fairness.metrics import (
    compute_all_fairness_metrics,
    compute_exposure_counts,
    gini_coefficient,
)
from src.models.als import ALSRecommender
from src.models.baselines import BaseRecommender


def _compute_ndcg_at_k(
    model: BaseRecommender,
    test_data: pl.DataFrame,
    k: int,
    n_eval_users: int = 1000,
    seed: int = 42,
) -> float:
    """Compute nDCG@K on test data for a sample of users.

    For each sampled user, the model recommends k items and we check
    how many of the user's actual clicked items appear in the list.
    """
    rng = np.random.default_rng(seed)

    # Get users who have clicks in test data
    test_clicks = test_data.filter(pl.col("clicked") == 1)
    active_users = test_clicks["user_id"].unique().to_numpy()

    if len(active_users) == 0:
        return 0.0

    n_eval = min(n_eval_users, len(active_users))
    sampled_users = rng.choice(active_users, size=n_eval, replace=False)

    # Build ground truth: user -> set of clicked advertiser IDs
    ground_truth: dict[int, set[int]] = {}
    for u in sampled_users:
        clicked_ads = test_clicks.filter(pl.col("user_id") == int(u))[
            "advertiser_id"
        ].to_list()
        ground_truth[int(u)] = set(clicked_ads)

    ndcg_sum = 0.0
    n_valid = 0

    for u in sampled_users:
        uid = int(u)
        relevant = ground_truth.get(uid, set())
        if not relevant:
            continue

        recs = model.recommend(uid, k)

        # DCG: sum 1/log2(rank+1) for relevant items in recommended list
        dcg = 0.0
        for rank, ad_id in enumerate(recs):
            if ad_id in relevant:
                dcg += 1.0 / np.log2(rank + 2)  # rank is 0-indexed

        # Ideal DCG: all relevant items at the top
        ideal_dcg = sum(
            1.0 / np.log2(i + 2) for i in range(min(len(relevant), k))
        )

        if ideal_dcg > 0:
            ndcg_sum += dcg / ideal_dcg
            n_valid += 1

    return ndcg_sum / max(n_valid, 1)


def _compute_exposure_metrics(
    model: BaseRecommender,
    n_advertisers: int,
    k: int,
    n_eval_users: int = 1000,
    n_users: int | None = None,
    cold_start_mask: np.ndarray | None = None,
    seed: int = 42,
) -> dict[str, float]:
    """Compute fairness metrics from model recommendations."""
    rng = np.random.default_rng(seed)
    max_uid = n_users if n_users is not None else 50000
    sampled_users = rng.choice(max_uid, size=min(n_eval_users, max_uid), replace=False)

    rec_lists = {}
    for u in sampled_users:
        rec_lists[int(u)] = model.recommend(int(u), k)

    exposure = compute_exposure_counts(rec_lists, n_advertisers)
    return compute_all_fairness_metrics(exposure, cold_start_mask=cold_start_mask)


class Trainer:
    """Orchestrates model training for both phases."""

    def __init__(
        self,
        config: Phase1Config,
        seed: int = 42,
    ):
        self.config = config
        self.seed = seed
        self.checkpoint_dir = Path("checkpoints")
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def train_phase1(
        self,
        train_data: pl.DataFrame,
        test_data: pl.DataFrame,
        n_eval_users: int = 1000,
        cold_start_mask: np.ndarray | None = None,
    ) -> dict:
        """Train ALS with post-hoc cvxpy fairness.

        Steps:
        1. Train ALS model (alternating least squares)
        2. Evaluate relevance (nDCG@K) and fairness (Gini) after training
        3. Apply cvxpy post-hoc fairness re-ranking
        4. Evaluate again after fairness adjustment

        Returns dict with metrics before and after fairness.
        """
        model_config = self.config.model
        fairness_config = self.config.fairness
        eval_config = self.config.evaluation
        k = eval_config.primary_k

        print("=" * 60)
        print("Phase 1 Training: ALS + cvxpy Fairness")
        print("=" * 60)

        # --- Step 1: Train ALS ---
        print(f"\n[1] Training ALS (n_factors={model_config.n_factors}, "
              f"reg={model_config.regularization}, "
              f"iterations={model_config.n_iterations})")

        als = ALSRecommender(
            n_factors=model_config.n_factors,
            regularization=model_config.regularization,
            n_iterations=model_config.n_iterations,
            seed=self.seed,
        )
        als.fit(train_data)

        # --- Step 2: Evaluate before fairness ---
        print(f"\n[2] Evaluating ALS (before fairness)...")
        ndcg_before = _compute_ndcg_at_k(
            als, test_data, k, n_eval_users=n_eval_users, seed=self.seed
        )
        fairness_before = _compute_exposure_metrics(
            als, als.n_advertisers, k,
            n_eval_users=n_eval_users,
            n_users=als.n_users,
            cold_start_mask=cold_start_mask,
            seed=self.seed,
        )
        print(f"  nDCG@{k}: {ndcg_before:.4f}")
        print(f"  Gini:     {fairness_before['gini']:.4f}")
        print(f"  Entropy:  {fairness_before['entropy']:.4f}")

        # --- Step 3: Apply cvxpy post-hoc fairness ---
        print(f"\n[3] Applying cvxpy fairness re-ranking "
              f"(lambda={fairness_config.lambda_fairness})...")

        fair_model = _FairALSWrapper(
            als_model=als,
            lambda_fairness=fairness_config.lambda_fairness,
            k=k,
            n_eval_users=n_eval_users,
            seed=self.seed,
        )

        # --- Step 4: Evaluate after fairness ---
        print(f"\n[4] Evaluating ALS + cvxpy fairness...")
        ndcg_after = _compute_ndcg_at_k(
            fair_model, test_data, k, n_eval_users=n_eval_users, seed=self.seed
        )
        fairness_after = _compute_exposure_metrics(
            fair_model, als.n_advertisers, k,
            n_eval_users=n_eval_users,
            n_users=als.n_users,
            cold_start_mask=cold_start_mask,
            seed=self.seed,
        )
        print(f"  nDCG@{k}: {ndcg_after:.4f}")
        print(f"  Gini:     {fairness_after['gini']:.4f}")
        print(f"  Entropy:  {fairness_after['entropy']:.4f}")

        gini_improvement = (
            (fairness_before["gini"] - fairness_after["gini"])
            / max(fairness_before["gini"], 1e-8)
            * 100
        )
        print(f"\n  Gini improvement: {gini_improvement:.1f}%")

        # Save checkpoint
        checkpoint_path = self.checkpoint_dir / "als_phase1.pt"
        torch.save(
            {
                "U": als.U,
                "V": als.V,
                "n_users": als.n_users,
                "n_advertisers": als.n_advertisers,
                "config": model_config.model_dump(),
            },
            checkpoint_path,
        )
        print(f"\n  Checkpoint saved: {checkpoint_path}")

        results = {
            "model": als,
            "fair_model": fair_model,
            "before_fairness": {
                "ndcg": ndcg_before,
                **fairness_before,
            },
            "after_fairness": {
                "ndcg": ndcg_after,
                **fairness_after,
            },
            "gini_improvement_pct": gini_improvement,
        }
        return results


class _FairALSWrapper(BaseRecommender):
    """Wraps an ALS model with cvxpy post-hoc fairness re-ranking.

    For recommend(), generates scores for a set of candidate advertisers,
    runs cvxpy fair_rerank, and returns the fairness-adjusted top-k.

    For predict(), returns the raw ALS scores (fairness is applied at
    the recommendation/ranking level, not the scoring level).
    """

    def __init__(
        self,
        als_model: ALSRecommender,
        lambda_fairness: float = 0.5,
        k: int = 10,
        n_eval_users: int = 1000,
        seed: int = 42,
    ):
        self.als = als_model
        self.lambda_fairness = lambda_fairness
        self.k = k
        self.seed = seed
        self._reranked_cache: dict[int, list[int]] = {}
        self._cache_built = False

    def fit(self, train_data: pl.DataFrame) -> None:
        """ALS is already trained; this is a wrapper."""
        pass

    def predict(self, user_ids: np.ndarray, candidate_ad_ids: np.ndarray) -> np.ndarray:
        """Return raw ALS scores (fairness applied at recommend level)."""
        return self.als.predict(user_ids, candidate_ad_ids)

    def recommend(self, user_id: int, k: int) -> list[int]:
        """Fair recommendation via per-user cvxpy re-ranking.

        For each user, scores all advertisers with ALS, then solves a
        single-user cvxpy subproblem penalizing over-exposed advertisers.
        """
        # Score all advertisers for this user
        all_ads = np.arange(self.als.n_advertisers)
        users = np.full(self.als.n_advertisers, user_id)
        scores = self.als.predict(users, all_ads).astype(np.float64)

        # Single-user fair rerank: reshape to (1, n_candidates)
        scores_2d = scores.reshape(1, -1)
        target = create_uniform_target(self.als.n_advertisers)

        allocation = fair_rerank(
            scores=scores_2d,
            exposure_target=target,
            lambda_fairness=self.lambda_fairness,
            k=k,
            n_iterations=3,
            dual_step_size=0.1,
        )

        recs = extract_top_k_from_allocation(allocation, k=k)
        return recs.get(0, list(range(k)))
