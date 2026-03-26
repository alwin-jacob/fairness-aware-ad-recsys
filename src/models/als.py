"""Alternating Least Squares matrix factorization in PyTorch.

Implements implicit-feedback ALS directly — not a library call.

Algorithm (Hu, Koren & Volinsky, 2008):
  For implicit feedback, we observe interaction counts r_ui and define:
    - preference:  p_ui = 1 if r_ui > 0 else 0
    - confidence:  c_ui = 1 + alpha * r_ui

  The objective minimizes:
    sum_{u,i} c_ui * (p_ui - u_u^T v_i)^2 + lambda * (||U||^2 + ||V||^2)

  ALS alternates between:
    1. Fix V, solve for each u_u:
         u_u = (V^T C^u V + lambda I)^{-1} V^T C^u p_u
    2. Fix U, solve for each v_i:
         v_i = (U^T C^i U + lambda I)^{-1} U^T C^i p_i

  where C^u = diag(c_u1, ..., c_uI) is a diagonal confidence matrix for user u.

  The key identity that avoids building the full C^u:
    V^T C^u V = V^T V + V^T (C^u - I) V

  Since (C^u - I) is nonzero only for items user u interacted with, this
  is computed as:
    V^T V + sum_{i: r_ui > 0} (c_ui - 1) * v_i v_i^T

  This uses torch.linalg.solve for the least squares steps, which is what
  makes it ALS and not SGD-based MF.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import torch
from tqdm import trange

from src.models.baselines import BaseRecommender


class ALSRecommender(BaseRecommender):
    """Implicit-feedback ALS matrix factorization.

    Args:
        n_factors: embedding dimension for users and items.
        regularization: L2 regularization weight (lambda).
        n_iterations: number of ALS iterations (full U + V solve passes).
        alpha: confidence scaling — confidence = 1 + alpha * interaction_count.
        seed: random seed for reproducibility.
        device: torch device ("cpu", "cuda", etc.).
    """

    def __init__(
        self,
        n_factors: int = 128,
        regularization: float = 0.01,
        n_iterations: int = 20,
        alpha: float = 40.0,
        seed: int = 42,
        device: str | None = None,
    ):
        self.n_factors = n_factors
        self.regularization = regularization
        self.n_iterations = n_iterations
        self.alpha = alpha
        self.seed = seed

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.U: torch.Tensor | None = None  # (n_users, n_factors)
        self.V: torch.Tensor | None = None  # (n_advertisers, n_factors)
        self.n_users: int = 0
        self.n_advertisers: int = 0

    def fit(self, train_data: pl.DataFrame) -> None:
        """Train ALS on implicit feedback interactions.

        Builds a user-item interaction count matrix from the training data,
        computes confidence weights, and alternates between solving for
        user and item factors via torch.linalg.solve.
        """
        torch.manual_seed(self.seed)

        self.n_users = int(train_data["user_id"].max()) + 1
        self.n_advertisers = int(train_data["advertiser_id"].max()) + 1

        # Build interaction count matrix as sparse structure:
        # For each (user, advertiser) pair, count total interactions
        interaction_counts = (
            train_data.group_by("user_id", "advertiser_id")
            .agg(pl.col("clicked").count().alias("count"))
        )

        user_ids = interaction_counts["user_id"].to_numpy().astype(np.int64)
        item_ids = interaction_counts["advertiser_id"].to_numpy().astype(np.int64)
        counts = interaction_counts["count"].to_numpy().astype(np.float64)

        # Build per-user and per-item sparse interaction lists
        # user_items[u] = list of (item_id, confidence_minus_1)
        # item_users[i] = list of (user_id, confidence_minus_1)
        user_items: list[list[tuple[int, float]]] = [[] for _ in range(self.n_users)]
        item_users: list[list[tuple[int, float]]] = [[] for _ in range(self.n_advertisers)]

        for idx in range(len(user_ids)):
            u = int(user_ids[idx])
            i = int(item_ids[idx])
            c_ui_minus_1 = self.alpha * float(counts[idx])  # c_ui - 1
            user_items[u].append((i, c_ui_minus_1))
            item_users[i].append((u, c_ui_minus_1))

        # Build preference vectors (binary: 1 if user interacted with item)
        # Stored sparsely via user_items/item_users above

        # Initialize factors randomly
        d = self.n_factors
        self.U = torch.randn(self.n_users, d, dtype=torch.float64, device=self.device) * 0.01
        self.V = torch.randn(self.n_advertisers, d, dtype=torch.float64, device=self.device) * 0.01

        reg_eye = self.regularization * torch.eye(d, dtype=torch.float64, device=self.device)

        for iteration in trange(self.n_iterations, desc="ALS"):
            # --- Step 1: Fix V, solve for U ---
            # Precompute V^T V (shared across all users)
            VtV = self.V.T @ self.V  # (d, d)

            for u in range(self.n_users):
                interactions = user_items[u]
                if not interactions:
                    # No interactions — regularize to zero
                    self.U[u] = 0.0
                    continue

                item_indices = [pair[0] for pair in interactions]
                conf_minus_1 = torch.tensor(
                    [pair[1] for pair in interactions],
                    dtype=torch.float64,
                    device=self.device,
                )

                # V_u = V[items_of_u]  — (n_interactions, d)
                V_u = self.V[item_indices]

                # A = V^T V + V_u^T diag(c-1) V_u + lambda I
                # = VtV + sum_i (c_ui - 1) * v_i v_i^T + lambda I
                A = VtV + (V_u.T * conf_minus_1.unsqueeze(0)) @ V_u + reg_eye

                # b = V_u^T (diag(c) p_u)  where p_u = 1 for all observed items
                #   = V_u^T c_u  where c_u = conf_minus_1 + 1
                c_u = conf_minus_1 + 1.0
                b = V_u.T @ c_u  # (d,)

                # Solve A u_u = b
                self.U[u] = torch.linalg.solve(A, b)

            # --- Step 2: Fix U, solve for V ---
            # Precompute U^T U (shared across all items)
            UtU = self.U.T @ self.U  # (d, d)

            for i in range(self.n_advertisers):
                interactions = item_users[i]
                if not interactions:
                    self.V[i] = 0.0
                    continue

                user_indices = [pair[0] for pair in interactions]
                conf_minus_1 = torch.tensor(
                    [pair[1] for pair in interactions],
                    dtype=torch.float64,
                    device=self.device,
                )

                # U_i = U[users_of_i]  — (n_interactions, d)
                U_i = self.U[user_indices]

                # A = U^T U + U_i^T diag(c-1) U_i + lambda I
                A = UtU + (U_i.T * conf_minus_1.unsqueeze(0)) @ U_i + reg_eye

                # b = U_i^T c_i
                c_i = conf_minus_1 + 1.0
                b = U_i.T @ c_i  # (d,)

                # Solve A v_i = b
                self.V[i] = torch.linalg.solve(A, b)

    def predict(self, user_ids: np.ndarray, candidate_ad_ids: np.ndarray) -> np.ndarray:
        """Score user-ad pairs: score(u, i) = U[u] dot V[i]."""
        if self.U is None or self.V is None:
            raise RuntimeError("Model not fitted. Call fit() first.")

        u_factors = self.U[
            torch.from_numpy(user_ids.astype(np.int64)).to(self.device)
        ]
        v_factors = self.V[
            torch.from_numpy(candidate_ad_ids.astype(np.int64)).to(self.device)
        ]

        scores = (u_factors * v_factors).sum(dim=1)
        return scores.cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def recommend(self, user_id: int, k: int) -> list[int]:
        """Return top-k advertiser IDs for a given user."""
        if self.U is None or self.V is None:
            raise RuntimeError("Model not fitted. Call fit() first.")

        u_vec = self.U[user_id].unsqueeze(0)  # (1, d)
        scores = (u_vec @ self.V.T).squeeze(0)  # (n_advertisers,)
        scores_np = scores.cpu().numpy()

        top_k = np.argpartition(scores_np, -k)[-k:]
        top_k = top_k[np.argsort(scores_np[top_k])[::-1]]
        return top_k.tolist()
