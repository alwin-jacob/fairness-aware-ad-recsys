"""Redis caching for model predictions and feature embeddings.

Cache keys:
- user:{id}         — user embedding vector (TTL: 5min)
- adv:{id}          — advertiser embedding vector (TTL: 5min)
- rec:{user_id}:{k} — recent recommendation list (TTL: 30sec)
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np


class PredictionCache:
    """Async Redis cache for embeddings and recommendations.

    Falls back to no-op if Redis is unavailable, so the server
    still works without Redis (just slower).
    """

    def __init__(self, host: str = "localhost", port: int = 6379, ttl: int = 300):
        self.host = host
        self.port = port
        self.ttl = ttl
        self.rec_ttl = 30  # shorter TTL for recommendations
        self._redis: Any = None
        self._available = False

    async def connect(self) -> None:
        """Attempt Redis connection. Silently disable if unavailable."""
        try:
            import redis.asyncio as aioredis

            self._redis = aioredis.Redis(
                host=self.host, port=self.port, decode_responses=False
            )
            await self._redis.ping()
            self._available = True
        except Exception:
            self._available = False
            self._redis = None

    async def close(self) -> None:
        if self._redis is not None:
            await self._redis.close()

    @property
    def available(self) -> bool:
        return self._available

    # --- User embeddings ---

    async def get_user_embedding(self, user_id: int) -> np.ndarray | None:
        if not self._available:
            return None
        try:
            data = await self._redis.get(f"user:{user_id}")
            if data is not None:
                return np.frombuffer(data, dtype=np.float32)
        except Exception:
            pass
        return None

    async def set_user_embedding(self, user_id: int, embedding: np.ndarray) -> None:
        if not self._available:
            return
        try:
            await self._redis.setex(
                f"user:{user_id}",
                self.ttl,
                embedding.astype(np.float32).tobytes(),
            )
        except Exception:
            pass

    # --- Advertiser embeddings ---

    async def get_advertiser_embedding(self, adv_id: int) -> np.ndarray | None:
        if not self._available:
            return None
        try:
            data = await self._redis.get(f"adv:{adv_id}")
            if data is not None:
                return np.frombuffer(data, dtype=np.float32)
        except Exception:
            pass
        return None

    async def set_advertiser_embedding(self, adv_id: int, embedding: np.ndarray) -> None:
        if not self._available:
            return
        try:
            await self._redis.setex(
                f"adv:{adv_id}",
                self.ttl,
                embedding.astype(np.float32).tobytes(),
            )
        except Exception:
            pass

    # --- Recommendations ---

    async def get_recommendation(self, user_id: int, k: int) -> list[int] | None:
        if not self._available:
            return None
        try:
            data = await self._redis.get(f"rec:{user_id}:{k}")
            if data is not None:
                return json.loads(data)
        except Exception:
            pass
        return None

    async def set_recommendation(
        self, user_id: int, k: int, ad_ids: list[int]
    ) -> None:
        if not self._available:
            return
        try:
            await self._redis.setex(
                f"rec:{user_id}:{k}",
                self.rec_ttl,
                json.dumps(ad_ids),
            )
        except Exception:
            pass

    # --- Stats ---

    async def get_stats(self) -> dict:
        """Return cache statistics."""
        if not self._available:
            return {"available": False}
        try:
            info = await self._redis.info("stats")
            return {
                "available": True,
                "hits": info.get("keyspace_hits", 0),
                "misses": info.get("keyspace_misses", 0),
                "hit_rate": (
                    info.get("keyspace_hits", 0)
                    / max(
                        info.get("keyspace_hits", 0) + info.get("keyspace_misses", 0), 1
                    )
                ),
            }
        except Exception:
            return {"available": True, "error": "could not fetch stats"}
