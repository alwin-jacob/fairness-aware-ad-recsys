"""Multi-objective Optuna hyperparameter optimization.

Phase 1: maximize nDCG@10, minimize advertiser Gini coefficient.
  Tunes: ALS n_factors, regularization, fairness lambda.

Phase 2: maximize nDCG@10, minimize Gini, maximize revenue/impression.
  Tunes: DCNv3 layers, dropout, LR, fairness lambda, Thompson prior.
  (Phase 2 objective to be added later.)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import optuna
import polars as pl

from src.data.schema import OptunaConfig, Phase1Config
from src.fairness.cvxpy_constraints import (
    create_uniform_target,
    extract_top_k_from_allocation,
    fair_rerank,
)
from src.fairness.metrics import compute_exposure_counts, gini_coefficient
from src.models.als import ALSRecommender
from src.training.trainer import _compute_exposure_metrics, _compute_ndcg_at_k


def create_study(config: OptunaConfig, seed: int = 42) -> optuna.Study:
    """Create a multi-objective Optuna study.

    Args:
        config: Optuna configuration with objectives and directions.
        seed: random seed for the TPE sampler.

    Returns:
        Configured optuna.Study with TPE sampler.
    """
    return optuna.create_study(
        directions=config.directions,
        sampler=optuna.samplers.TPESampler(seed=seed),
    )


def phase1_objective(
    trial: optuna.Trial,
    config: Phase1Config,
    train_data: pl.DataFrame,
    val_data: pl.DataFrame,
    n_eval_users: int = 500,
    cold_start_mask: np.ndarray | None = None,
) -> tuple[float, float]:
    """Phase 1 Optuna objective: (nDCG@10, advertiser_gini).

    Tunes:
    - n_factors: ALS embedding dimension [32, 256]
    - regularization: L2 penalty [1e-4, 1.0] log scale
    - lambda_fairness: fairness weight [0.0, 2.0]
    - alpha: confidence scaling [1.0, 100.0]
    - n_iterations: ALS iterations [5, 30]

    Returns (nDCG@10, gini) — Optuna maximizes nDCG and minimizes gini.
    """
    # Suggest hyperparameters
    n_factors = trial.suggest_int("n_factors", 32, 256, step=32)
    regularization = trial.suggest_float("regularization", 1e-4, 1.0, log=True)
    lambda_fairness = trial.suggest_float("lambda_fairness", 0.0, 2.0)
    alpha = trial.suggest_float("alpha", 1.0, 100.0, log=True)
    n_iterations = trial.suggest_int("n_iterations", 5, 30)

    k = config.evaluation.primary_k
    seed = config.seed

    # Train ALS with suggested hyperparameters
    als = ALSRecommender(
        n_factors=n_factors,
        regularization=regularization,
        n_iterations=n_iterations,
        alpha=alpha,
        seed=seed,
    )
    als.fit(train_data)

    # Evaluate raw nDCG (before fairness)
    ndcg = _compute_ndcg_at_k(
        als, val_data, k, n_eval_users=n_eval_users, seed=seed
    )

    # Compute exposure Gini after fairness re-ranking
    # Use a sample of users to keep tuning fast
    rng = np.random.default_rng(seed)
    eval_user_ids = rng.choice(
        als.n_users, size=min(n_eval_users, als.n_users), replace=False
    )

    # Build score matrix for sampled users
    all_ads = np.arange(als.n_advertisers)
    rec_lists: dict[int, list[int]] = {}

    if lambda_fairness > 0:
        # Apply cvxpy fairness for Gini computation
        # Score all candidates for each eval user
        score_matrix = np.zeros(
            (len(eval_user_ids), als.n_advertisers), dtype=np.float64
        )
        for idx, uid in enumerate(eval_user_ids):
            users_arr = np.full(als.n_advertisers, uid)
            score_matrix[idx] = als.predict(users_arr, all_ads).astype(np.float64)

        target = create_uniform_target(als.n_advertisers)
        allocation = fair_rerank(
            scores=score_matrix,
            exposure_target=target,
            lambda_fairness=lambda_fairness,
            k=k,
            n_iterations=5,
            dual_step_size=0.15,
        )
        rec_lists = extract_top_k_from_allocation(allocation, k=k)
        # Remap keys from 0..n_eval to actual user IDs
        rec_lists = {
            int(eval_user_ids[i]): recs
            for i, recs in rec_lists.items()
        }
    else:
        # No fairness — just use raw top-k
        for uid in eval_user_ids:
            rec_lists[int(uid)] = als.recommend(int(uid), k)

    exposure = compute_exposure_counts(rec_lists, als.n_advertisers)
    advertiser_gini = gini_coefficient(exposure)

    print(
        f"  Trial {trial.number}: n_factors={n_factors}, reg={regularization:.4f}, "
        f"lambda={lambda_fairness:.2f}, alpha={alpha:.1f}, iters={n_iterations} "
        f"→ nDCG@{k}={ndcg:.4f}, Gini={advertiser_gini:.4f}"
    )

    return ndcg, advertiser_gini


def run_phase1_tuning(
    config: Phase1Config,
    train_data: pl.DataFrame,
    val_data: pl.DataFrame,
    n_trials: int | None = None,
    n_eval_users: int = 500,
    cold_start_mask: np.ndarray | None = None,
) -> tuple[optuna.Study, dict[str, Any]]:
    """Run full Phase 1 Optuna multi-objective tuning.

    Args:
        config: Phase 1 configuration.
        train_data: training interactions DataFrame.
        val_data: validation/test interactions DataFrame.
        n_trials: number of trials (overrides config if provided).
        n_eval_users: users to sample for evaluation.
        cold_start_mask: boolean mask for cold-start advertisers.

    Returns:
        (study, best_params) where best_params are from the trial
        on the Pareto front with the best nDCG.
    """
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    study = create_study(config.optuna, seed=config.seed)
    trials = n_trials if n_trials is not None else config.optuna.n_trials

    print(f"\nStarting Optuna tuning: {trials} trials")
    print(f"Objectives: {config.optuna.objectives}")
    print(f"Directions: {config.optuna.directions}")
    print()

    study.optimize(
        lambda trial: phase1_objective(
            trial, config, train_data, val_data,
            n_eval_users=n_eval_users,
            cold_start_mask=cold_start_mask,
        ),
        n_trials=trials,
        show_progress_bar=True,
    )

    # Extract Pareto-optimal trials
    pareto_trials = study.best_trials
    print(f"\nPareto-optimal trials: {len(pareto_trials)}")

    for t in pareto_trials:
        ndcg, gini = t.values
        print(f"  Trial {t.number}: nDCG={ndcg:.4f}, Gini={gini:.4f} — {t.params}")

    # Select the best trial: highest nDCG among Pareto-optimal
    best_trial = max(pareto_trials, key=lambda t: t.values[0])
    best_params = best_trial.params

    print(f"\nBest trial (max nDCG on Pareto front): #{best_trial.number}")
    print(f"  nDCG@10={best_trial.values[0]:.4f}, Gini={best_trial.values[1]:.4f}")
    print(f"  Params: {best_params}")

    return study, best_params


def train_with_best_params(
    config: Phase1Config,
    best_params: dict[str, Any],
    train_data: pl.DataFrame,
    test_data: pl.DataFrame,
    n_eval_users: int = 1000,
    cold_start_mask: np.ndarray | None = None,
) -> dict:
    """Re-train with the best hyperparameters from Optuna and evaluate.

    Args:
        config: Phase 1 configuration.
        best_params: best hyperparameters from run_phase1_tuning().
        train_data: full training data.
        test_data: held-out test data.
        n_eval_users: number of users for evaluation.
        cold_start_mask: boolean mask for cold-start advertisers.

    Returns:
        Results dict with model, metrics, and params.
    """
    from src.training.trainer import Trainer

    # Override config with best params
    config.model.n_factors = best_params["n_factors"]
    config.model.regularization = best_params["regularization"]
    config.model.n_iterations = best_params["n_iterations"]
    config.fairness.lambda_fairness = best_params["lambda_fairness"]

    print(f"\nRe-training with best params: {best_params}")

    trainer = Trainer(config=config, seed=config.seed)
    results = trainer.train_phase1(
        train_data=train_data,
        test_data=test_data,
        n_eval_users=n_eval_users,
        cold_start_mask=cold_start_mask,
    )
    results["best_params"] = best_params

    return results
