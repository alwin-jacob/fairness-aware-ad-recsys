"""Model loading and batch/single inference.

Loads a trained ALS model from checkpoint and provides fast
inference methods for the serving layer.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from src.models.als import ALSRecommender
from src.models.baselines import BaseRecommender


class InferenceEngine:
    """Wraps a trained model for serving-time inference.

    Optimizations for low latency:
    - Pre-loads embeddings to CPU tensors (avoids disk I/O per request)
    - NumPy-based scoring for single/batch requests
    - Precomputed item norms for fast top-k via dot product
    """

    def __init__(self):
        self.model: BaseRecommender | None = None
        self._user_embeddings: np.ndarray | None = None  # (n_users, d)
        self._item_embeddings: np.ndarray | None = None  # (n_items, d)
        self.n_users: int = 0
        self.n_advertisers: int = 0
        self.ready: bool = False

    def load_checkpoint(self, checkpoint_path: str) -> None:
        """Load an ALS model from a PyTorch checkpoint.

        Expected checkpoint keys: U, V, n_users, n_advertisers, config.
        """
        path = Path(checkpoint_path)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")

        checkpoint = torch.load(path, map_location="cpu", weights_only=True)

        self.n_users = int(checkpoint["n_users"])
        self.n_advertisers = int(checkpoint["n_advertisers"])

        # Convert to numpy for fast CPU inference
        self._user_embeddings = checkpoint["U"].numpy().astype(np.float32)
        self._item_embeddings = checkpoint["V"].numpy().astype(np.float32)

        # Also build a BaseRecommender-compatible model object
        config = checkpoint.get("config", {})
        als = ALSRecommender(
            n_factors=self._user_embeddings.shape[1],
            seed=42,
        )
        als.n_users = self.n_users
        als.n_advertisers = self.n_advertisers
        als.U = checkpoint["U"]
        als.V = checkpoint["V"]
        self.model = als
        self.ready = True

    def load_model(self, model: BaseRecommender) -> None:
        """Load a pre-trained model directly (for testing without checkpoints)."""
        self.model = model

        if isinstance(model, ALSRecommender) and model.U is not None:
            self._user_embeddings = model.U.cpu().numpy().astype(np.float32)
            self._item_embeddings = model.V.cpu().numpy().astype(np.float32)
            self.n_users = model.n_users
            self.n_advertisers = model.n_advertisers

        self.ready = True

    def score(self, user_id: int, ad_ids: list[int]) -> list[float]:
        """Score a single user against a list of candidate ads."""
        if self._user_embeddings is not None:
            u_vec = self._user_embeddings[user_id]  # (d,)
            v_vecs = self._item_embeddings[ad_ids]  # (len, d)
            scores = v_vecs @ u_vec  # (len,)
            return scores.tolist()

        user_arr = np.full(len(ad_ids), user_id, dtype=np.int64)
        ad_arr = np.array(ad_ids, dtype=np.int64)
        return self.model.predict(user_arr, ad_arr).tolist()

    def recommend(self, user_id: int, k: int) -> list[dict]:
        """Generate top-k recommendations for a single user.

        Returns list of {"ad_id": int, "score": float} dicts.
        """
        if self._user_embeddings is not None:
            u_vec = self._user_embeddings[user_id]  # (d,)
            scores = self._item_embeddings @ u_vec  # (n_advertisers,)
            top_k_idx = np.argpartition(scores, -k)[-k:]
            top_k_idx = top_k_idx[np.argsort(scores[top_k_idx])[::-1]]
            return [
                {"ad_id": int(idx), "score": float(scores[idx])}
                for idx in top_k_idx
            ]

        ad_ids = self.model.recommend(user_id, k)
        user_arr = np.full(len(ad_ids), user_id, dtype=np.int64)
        ad_arr = np.array(ad_ids, dtype=np.int64)
        scores = self.model.predict(user_arr, ad_arr)
        return [
            {"ad_id": int(aid), "score": float(s)}
            for aid, s in zip(ad_ids, scores)
        ]

    def recommend_batch(self, user_ids: list[int], k: int) -> list[list[dict]]:
        """Generate top-k recommendations for multiple users."""
        return [self.recommend(uid, k) for uid in user_ids]

    def get_user_embedding(self, user_id: int) -> np.ndarray | None:
        """Return user embedding vector if available."""
        if self._user_embeddings is not None and 0 <= user_id < self.n_users:
            return self._user_embeddings[user_id]
        return None

    def get_advertiser_embedding(self, adv_id: int) -> np.ndarray | None:
        """Return advertiser embedding vector if available."""
        if self._item_embeddings is not None and 0 <= adv_id < self.n_advertisers:
            return self._item_embeddings[adv_id]
        return None
