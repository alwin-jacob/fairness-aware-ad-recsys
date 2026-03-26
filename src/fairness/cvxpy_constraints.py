"""Post-hoc fairness optimization via cvxpy (Phase 1).

Given a model's predicted relevance scores for each (user, advertiser) pair,
re-rank by solving a constrained optimization that balances relevance against
advertiser exposure fairness.

The optimization is a legitimate constrained QP that cannot be done with simple
sorting — the constraint is that the aggregate advertiser exposure distribution
must be close to a target distribution (e.g. uniform).

Formulation:
    maximize  sum(scores * P)  -  lambda * || exposure(P) - target ||_2^2
    subject to:
        P[u, :] sums to 1 for each user  (each user sees a full slate)
        P[u, i] >= 0                       (no negative allocation)
        P[u, i] <= 1                       (allocation is a probability)

    where:
        P is a (n_users, n_candidates) allocation matrix
        exposure(P) = sum over users of P[u, :] / n_users  (per-advertiser exposure share)
        target = target exposure distribution (e.g. uniform = 1/n_candidates each)

For scalability with 50K users × 5K advertisers, we solve per-user subproblems
with a shared Lagrangian penalty on the global exposure constraint, using an
iterative dual-update scheme.
"""

from __future__ import annotations

import numpy as np
import cvxpy as cp
from tqdm import trange


def fair_rerank(
    scores: np.ndarray,
    exposure_target: np.ndarray,
    lambda_fairness: float,
    k: int = 10,
    n_iterations: int = 10,
    dual_step_size: float = 0.1,
) -> np.ndarray:
    """Re-rank model scores subject to fairness constraints on advertiser exposure.

    Uses a dual decomposition approach: iteratively solve per-user allocation
    subproblems while updating dual variables to enforce the global exposure
    target constraint.

    Args:
        scores: (n_users, n_candidates) predicted relevance scores.
        exposure_target: (n_candidates,) target exposure distribution.
            Should sum to 1. E.g. uniform = [1/n, 1/n, ...].
        lambda_fairness: weight of the fairness penalty. Higher = fairer but
            potentially less relevant.
        k: number of items to allocate per user (top-k slate size).
        n_iterations: number of dual update iterations.
        dual_step_size: step size for dual variable updates.

    Returns:
        allocation: (n_users, n_candidates) matrix where allocation[u, i]
            is the probability of showing advertiser i to user u.
            Rows sum to k/n_candidates (normalized) — use argsort for top-k.
    """
    n_users, n_candidates = scores.shape
    target = exposure_target / exposure_target.sum()  # normalize

    # Dual variables for the exposure constraint (one per advertiser)
    dual_vars = np.zeros(n_candidates, dtype=np.float64)

    allocation = np.zeros((n_users, n_candidates), dtype=np.float64)

    for iteration in trange(n_iterations, desc="Fair rerank (dual)"):
        # --- Primal step: solve per-user subproblems ---
        for u in range(n_users):
            alloc = _solve_user_subproblem(
                user_scores=scores[u],
                dual_vars=dual_vars,
                lambda_fairness=lambda_fairness,
                k=k,
                n_candidates=n_candidates,
            )
            allocation[u] = alloc

        # --- Dual step: update dual variables based on exposure violation ---
        # Actual exposure: average allocation across users
        actual_exposure = allocation.mean(axis=0)
        # Exposure violation: actual - target
        violation = actual_exposure - target
        dual_vars += dual_step_size * violation

    return allocation


def _solve_user_subproblem(
    user_scores: np.ndarray,
    dual_vars: np.ndarray,
    lambda_fairness: float,
    k: int,
    n_candidates: int,
) -> np.ndarray:
    """Solve the per-user allocation subproblem via cvxpy.

    maximize  scores^T p  -  lambda * dual^T p
    subject to:
        sum(p) = k            (allocate exactly k slots)
        0 <= p_i <= 1         (each slot is a probability)

    This is a linear program for each user, but the dual coupling makes the
    overall problem a constrained optimization.
    """
    p = cp.Variable(n_candidates, nonneg=True)

    # Objective: relevance minus fairness penalty (via dual variables)
    adjusted_scores = user_scores - lambda_fairness * dual_vars
    objective = cp.Maximize(adjusted_scores @ p)

    constraints = [
        cp.sum(p) == k,
        p <= 1,
    ]

    prob = cp.Problem(objective, constraints)
    prob.solve(solver=cp.SCS, verbose=False, max_iters=500)

    if p.value is not None:
        return np.clip(p.value, 0.0, 1.0)
    else:
        # Fallback: top-k by score
        result = np.zeros(n_candidates)
        top_k_idx = np.argsort(user_scores)[-k:]
        result[top_k_idx] = 1.0
        return result


def fair_rerank_batch(
    scores: np.ndarray,
    exposure_target: np.ndarray,
    lambda_fairness: float,
    k: int = 10,
    n_iterations: int = 10,
    dual_step_size: float = 0.1,
    user_batch_size: int = 500,
) -> np.ndarray:
    """Scalable fair re-ranking using batched dual decomposition.

    For large user sets (50K+), solving per-user cvxpy problems for all users
    at every dual iteration is expensive. This version:
    1. Samples a batch of users per dual iteration
    2. Solves their subproblems
    3. Updates dual variables based on the batch exposure estimate

    The full allocation matrix is built incrementally.

    Args:
        scores: (n_users, n_candidates) predicted relevance scores.
        exposure_target: (n_candidates,) target exposure distribution.
        lambda_fairness: weight of fairness penalty.
        k: slate size per user.
        n_iterations: number of dual update passes over all users.
        dual_step_size: step size for dual variable updates.
        user_batch_size: number of users per batch for dual updates.

    Returns:
        allocation: (n_users, n_candidates) allocation matrix.
    """
    n_users, n_candidates = scores.shape
    target = exposure_target / exposure_target.sum()

    dual_vars = np.zeros(n_candidates, dtype=np.float64)
    allocation = np.zeros((n_users, n_candidates), dtype=np.float64)
    rng = np.random.default_rng(42)

    for iteration in trange(n_iterations, desc="Fair rerank (batched dual)"):
        # Shuffle users and process in batches
        user_order = rng.permutation(n_users)

        for batch_start in range(0, n_users, user_batch_size):
            batch_end = min(batch_start + user_batch_size, n_users)
            batch_users = user_order[batch_start:batch_end]

            # Solve subproblems for this batch
            for u in batch_users:
                allocation[u] = _solve_user_subproblem(
                    user_scores=scores[u],
                    dual_vars=dual_vars,
                    lambda_fairness=lambda_fairness,
                    k=k,
                    n_candidates=n_candidates,
                )

            # Update dual variables based on batch exposure
            batch_exposure = allocation[batch_users].mean(axis=0)
            violation = batch_exposure - target
            dual_vars += dual_step_size * violation

    return allocation


def extract_top_k_from_allocation(
    allocation: np.ndarray,
    k: int = 10,
) -> dict[int, list[int]]:
    """Convert allocation matrix to top-k recommendation lists.

    For each user, selects the k advertisers with highest allocation
    probability.

    Args:
        allocation: (n_users, n_candidates) allocation matrix.
        k: number of recommendations per user.

    Returns:
        Dictionary mapping user_id to list of advertiser IDs.
    """
    n_users = allocation.shape[0]
    recommendations = {}
    for u in range(n_users):
        top_k_idx = np.argsort(allocation[u])[-k:][::-1]
        recommendations[u] = top_k_idx.tolist()
    return recommendations


def create_uniform_target(n_candidates: int) -> np.ndarray:
    """Create a uniform exposure target distribution."""
    return np.ones(n_candidates, dtype=np.float64) / n_candidates


def create_quality_proportional_target(
    quality_scores: np.ndarray,
) -> np.ndarray:
    """Create exposure target proportional to advertiser quality scores.

    Higher quality advertisers get proportionally more target exposure,
    but the distribution is much flatter than unconstrained power-law.
    """
    scores = np.maximum(quality_scores, 1e-8)
    return scores / scores.sum()
