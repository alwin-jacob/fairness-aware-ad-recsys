"""Baseline recommendation models for comparison.

Three baselines always present:
- RandomBaseline: scores ads uniformly at random (floor for all metrics)
- PopularityBaseline: scores ads by historical click count (no personalization)
- VanillaMF: standard matrix factorization with BPR loss in PyTorch
  (no fairness, no bias correction — the "what MF looks like without fairness" comparison)
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import polars as pl
import torch
import torch.nn as nn
from tqdm import trange


class BaseRecommender(ABC):
    """Abstract base class for all recommendation models."""

    @abstractmethod
    def fit(self, train_data: pl.DataFrame) -> None:
        """Train the model on interaction data.

        Args:
            train_data: DataFrame with columns [user_id, advertiser_id, clicked, ...].
        """
        ...

    @abstractmethod
    def predict(self, user_ids: np.ndarray, candidate_ad_ids: np.ndarray) -> np.ndarray:
        """Score user-ad pairs.

        Args:
            user_ids: array of shape (n,) — user IDs.
            candidate_ad_ids: array of shape (n,) — advertiser IDs (same length).

        Returns:
            Scores of shape (n,) — higher means more relevant.
        """
        ...

    @abstractmethod
    def recommend(self, user_id: int, k: int) -> list[int]:
        """Return top-k advertiser IDs for a given user.

        Args:
            user_id: single user ID.
            k: number of recommendations.

        Returns:
            List of advertiser IDs sorted by descending score.
        """
        ...


class RandomBaseline(BaseRecommender):
    """Scores ads uniformly at random. Floor for all metrics."""

    def __init__(self, seed: int = 42):
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.n_advertisers: int = 0

    def fit(self, train_data: pl.DataFrame) -> None:
        self.n_advertisers = train_data["advertiser_id"].max() + 1

    def predict(self, user_ids: np.ndarray, candidate_ad_ids: np.ndarray) -> np.ndarray:
        return self.rng.random(len(user_ids)).astype(np.float32)

    def recommend(self, user_id: int, k: int) -> list[int]:
        scores = self.rng.random(self.n_advertisers)
        top_k = np.argpartition(scores, -k)[-k:]
        top_k = top_k[np.argsort(scores[top_k])[::-1]]
        return top_k.tolist()


class PopularityBaseline(BaseRecommender):
    """Scores ads by historical click count — most popular first.

    Represents no personalization: every user gets the same ranking.
    """

    def __init__(self):
        self.click_counts: np.ndarray = np.array([])
        self.n_advertisers: int = 0

    def fit(self, train_data: pl.DataFrame) -> None:
        self.n_advertisers = train_data["advertiser_id"].max() + 1

        # Count clicks per advertiser
        click_stats = (
            train_data.filter(pl.col("clicked") == 1)
            .group_by("advertiser_id")
            .agg(pl.col("clicked").sum().alias("click_count"))
        )

        self.click_counts = np.zeros(self.n_advertisers, dtype=np.float32)
        adv_ids = click_stats["advertiser_id"].to_numpy()
        counts = click_stats["click_count"].to_numpy()
        self.click_counts[adv_ids] = counts.astype(np.float32)

    def predict(self, user_ids: np.ndarray, candidate_ad_ids: np.ndarray) -> np.ndarray:
        return self.click_counts[candidate_ad_ids]

    def recommend(self, user_id: int, k: int) -> list[int]:
        top_k = np.argpartition(self.click_counts, -k)[-k:]
        top_k = top_k[np.argsort(self.click_counts[top_k])[::-1]]
        return top_k.tolist()


class _BPRMatrixFactorization(nn.Module):
    """PyTorch module for BPR matrix factorization.

    User and item embedding matrices trained with Bayesian Personalized Ranking:
        BPR loss = -log(sigmoid(score_pos - score_neg))
    """

    def __init__(self, n_users: int, n_items: int, n_factors: int):
        super().__init__()
        self.user_embeddings = nn.Embedding(n_users, n_factors)
        self.item_embeddings = nn.Embedding(n_items, n_factors)

        # Xavier init for stable training
        nn.init.xavier_normal_(self.user_embeddings.weight)
        nn.init.xavier_normal_(self.item_embeddings.weight)

    def forward(
        self,
        user_ids: torch.Tensor,
        pos_ids: torch.Tensor,
        neg_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Compute BPR loss for a batch of (user, positive, negative) triplets."""
        u = self.user_embeddings(user_ids)    # (batch, factors)
        p = self.item_embeddings(pos_ids)     # (batch, factors)
        n = self.item_embeddings(neg_ids)     # (batch, factors)

        pos_scores = (u * p).sum(dim=1)       # (batch,)
        neg_scores = (u * n).sum(dim=1)       # (batch,)

        bpr_loss = -torch.log(torch.sigmoid(pos_scores - neg_scores) + 1e-8).mean()
        return bpr_loss

    def score(self, user_ids: torch.Tensor, item_ids: torch.Tensor) -> torch.Tensor:
        """Score user-item pairs (dot product of embeddings)."""
        u = self.user_embeddings(user_ids)
        v = self.item_embeddings(item_ids)
        return (u * v).sum(dim=1)

    def score_all_items(self, user_id: torch.Tensor) -> torch.Tensor:
        """Score a single user against all items."""
        u = self.user_embeddings(user_id).unsqueeze(0)   # (1, factors)
        all_v = self.item_embeddings.weight               # (n_items, factors)
        return (u * all_v).sum(dim=1)                     # (n_items,)


class VanillaMF(BaseRecommender):
    """Standard matrix factorization with BPR loss in PyTorch.

    No fairness constraints, no position bias correction.
    This is the "what MF looks like without fairness" comparison.

    Training uses BPR: for each observed (user, clicked_ad) pair, sample a
    random unobserved ad as negative, and optimize the ranking margin.
    """

    def __init__(
        self,
        n_factors: int = 64,
        learning_rate: float = 0.001,
        weight_decay: float = 1e-5,
        n_epochs: int = 30,
        batch_size: int = 4096,
        seed: int = 42,
        device: str | None = None,
    ):
        self.n_factors = n_factors
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.seed = seed

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model: _BPRMatrixFactorization | None = None
        self.n_users: int = 0
        self.n_advertisers: int = 0
        self.rng = np.random.default_rng(seed)

    def fit(self, train_data: pl.DataFrame) -> None:
        """Train BPR matrix factorization on click interactions."""
        torch.manual_seed(self.seed)

        self.n_users = train_data["user_id"].max() + 1
        self.n_advertisers = train_data["advertiser_id"].max() + 1

        self.model = _BPRMatrixFactorization(
            self.n_users, self.n_advertisers, self.n_factors
        ).to(self.device)

        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )

        # Extract positive interactions (clicked=1)
        positives = train_data.filter(pl.col("clicked") == 1)
        pos_user_ids = positives["user_id"].to_numpy()
        pos_adv_ids = positives["advertiser_id"].to_numpy()
        n_positives = len(pos_user_ids)

        if n_positives == 0:
            return

        # Build per-user positive sets for efficient negative sampling
        user_positive_sets: dict[int, set[int]] = {}
        for u, a in zip(pos_user_ids, pos_adv_ids):
            user_positive_sets.setdefault(int(u), set()).add(int(a))

        self.model.train()
        epoch_bar = trange(self.n_epochs, desc="VanillaMF")
        for epoch in epoch_bar:
            # Shuffle positives
            perm = self.rng.permutation(n_positives)
            users_shuffled = pos_user_ids[perm]
            items_shuffled = pos_adv_ids[perm]

            total_loss = 0.0
            n_batches = 0

            for start in range(0, n_positives, self.batch_size):
                end = min(start + self.batch_size, n_positives)
                batch_users = users_shuffled[start:end]
                batch_pos = items_shuffled[start:end]
                batch_size = end - start

                # Negative sampling: random ads not in user's positive set
                batch_neg = np.empty(batch_size, dtype=np.int64)
                for i in range(batch_size):
                    uid = int(batch_users[i])
                    pos_set = user_positive_sets.get(uid, set())
                    neg = self.rng.integers(0, self.n_advertisers)
                    attempts = 0
                    while neg in pos_set and attempts < 20:
                        neg = self.rng.integers(0, self.n_advertisers)
                        attempts += 1
                    batch_neg[i] = neg

                u_t = torch.from_numpy(batch_users).long().to(self.device)
                p_t = torch.from_numpy(batch_pos).long().to(self.device)
                n_t = torch.from_numpy(batch_neg).long().to(self.device)

                loss = self.model(u_t, p_t, n_t)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                n_batches += 1

            avg_loss = total_loss / max(n_batches, 1)
            epoch_bar.set_postfix(loss=f"{avg_loss:.4f}")

        self.model.eval()

    @torch.no_grad()
    def predict(self, user_ids: np.ndarray, candidate_ad_ids: np.ndarray) -> np.ndarray:
        """Score user-ad pairs via dot product of learned embeddings."""
        if self.model is None:
            raise RuntimeError("Model not fitted. Call fit() first.")

        u_t = torch.from_numpy(user_ids.astype(np.int64)).long().to(self.device)
        a_t = torch.from_numpy(candidate_ad_ids.astype(np.int64)).long().to(self.device)

        scores = self.model.score(u_t, a_t)
        return scores.cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def recommend(self, user_id: int, k: int) -> list[int]:
        """Return top-k advertiser IDs for a given user."""
        if self.model is None:
            raise RuntimeError("Model not fitted. Call fit() first.")

        u_t = torch.tensor(user_id, dtype=torch.long, device=self.device)
        scores = self.model.score_all_items(u_t).cpu().numpy()

        top_k = np.argpartition(scores, -k)[-k:]
        top_k = top_k[np.argsort(scores[top_k])[::-1]]
        return top_k.tolist()
