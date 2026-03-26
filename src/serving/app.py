"""FastAPI application for ad recommendation serving.

Endpoints:
    GET  /health              → {"status": "ok"}
    POST /recommend           → single-user recommendations
    POST /recommend/batch     → batch recommendations
    GET  /metrics             → Prometheus-format latency/throughput metrics
    GET  /fairness/dashboard  → current exposure distribution stats
"""

from __future__ import annotations

from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.serving.inference import InferenceEngine
from src.serving.middleware import LatencyMiddleware, tracker
from src.serving.redis_cache import PredictionCache

# --- Request/Response models ---


class RecommendRequest(BaseModel):
    user_id: int = Field(ge=0)
    k: int = Field(default=10, ge=1, le=100)


class BatchRecommendRequest(BaseModel):
    user_ids: list[int] = Field(min_length=1, max_length=1000)
    k: int = Field(default=10, ge=1, le=100)


class AdScore(BaseModel):
    ad_id: int
    score: float


class RecommendResponse(BaseModel):
    user_id: int
    ads: list[AdScore]


class BatchRecommendResponse(BaseModel):
    results: list[RecommendResponse]


# --- App state (shared across requests) ---

engine = InferenceEngine()
cache = PredictionCache()

# Exposure tracking for fairness dashboard
_exposure_counts: dict[int, int] = {}
_total_requests_served: int = 0


def _update_exposure(ad_ids: list[int]) -> None:
    """Track ad exposure for fairness monitoring."""
    global _total_requests_served
    _total_requests_served += 1
    for aid in ad_ids:
        _exposure_counts[aid] = _exposure_counts.get(aid, 0) + 1


# --- Lifespan ---


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize and clean up resources."""
    await cache.connect()
    yield
    await cache.close()


# --- App ---


def create_app() -> FastAPI:
    """Create the FastAPI application."""
    app = FastAPI(
        title="Fairness-Aware Ad Recommendation API",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.add_middleware(LatencyMiddleware)
    return app


app = create_app()


# --- Endpoints ---


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model_loaded": engine.ready,
        "redis_available": cache.available,
    }


@app.post("/recommend", response_model=RecommendResponse)
async def recommend(request: RecommendRequest):
    if not engine.ready:
        raise HTTPException(status_code=503, detail="Model not loaded")

    if request.user_id >= engine.n_users:
        raise HTTPException(status_code=400, detail="Invalid user_id")

    # Check cache
    cached = await cache.get_recommendation(request.user_id, request.k)
    if cached is not None:
        tracker.record_cache_hit()
        scores = engine.score(request.user_id, cached)
        ads = [AdScore(ad_id=aid, score=s) for aid, s in zip(cached, scores)]
        _update_exposure(cached)
        return RecommendResponse(user_id=request.user_id, ads=ads)

    tracker.record_cache_miss()

    # Generate recommendations
    results = engine.recommend(request.user_id, request.k)
    ad_ids = [r["ad_id"] for r in results]
    ads = [AdScore(ad_id=r["ad_id"], score=r["score"]) for r in results]

    # Cache result
    await cache.set_recommendation(request.user_id, request.k, ad_ids)

    # Cache embeddings
    user_emb = engine.get_user_embedding(request.user_id)
    if user_emb is not None:
        await cache.set_user_embedding(request.user_id, user_emb)

    _update_exposure(ad_ids)
    return RecommendResponse(user_id=request.user_id, ads=ads)


@app.post("/recommend/batch", response_model=BatchRecommendResponse)
async def recommend_batch(request: BatchRecommendRequest):
    if not engine.ready:
        raise HTTPException(status_code=503, detail="Model not loaded")

    results = []
    for uid in request.user_ids:
        if uid >= engine.n_users:
            results.append(RecommendResponse(user_id=uid, ads=[]))
            continue

        # Check cache per user
        cached = await cache.get_recommendation(uid, request.k)
        if cached is not None:
            tracker.record_cache_hit()
            scores = engine.score(uid, cached)
            ads = [AdScore(ad_id=aid, score=s) for aid, s in zip(cached, scores)]
            _update_exposure(cached)
            results.append(RecommendResponse(user_id=uid, ads=ads))
            continue

        tracker.record_cache_miss()
        recs = engine.recommend(uid, request.k)
        ad_ids = [r["ad_id"] for r in recs]
        ads = [AdScore(ad_id=r["ad_id"], score=r["score"]) for r in recs]

        await cache.set_recommendation(uid, request.k, ad_ids)
        _update_exposure(ad_ids)
        results.append(RecommendResponse(user_id=uid, ads=ads))

    return BatchRecommendResponse(results=results)


@app.get("/metrics")
async def metrics():
    """Return Prometheus-style metrics."""
    stats = tracker.get_stats()
    cache_stats = await cache.get_stats()

    # Format as Prometheus text
    latency = stats["latency_ms"]
    lines = [
        f"# HELP recsys_latency_ms Request latency in milliseconds",
        f"# TYPE recsys_latency_ms summary",
        f'recsys_latency_ms{{quantile="0.5"}} {latency["p50"]:.2f}',
        f'recsys_latency_ms{{quantile="0.95"}} {latency["p95"]:.2f}',
        f'recsys_latency_ms{{quantile="0.99"}} {latency["p99"]:.2f}',
        f"recsys_latency_ms_mean {latency['mean']:.2f}",
        f"",
        f"# HELP recsys_requests_total Total requests served",
        f"# TYPE recsys_requests_total counter",
        f"recsys_requests_total {stats['total_requests']}",
        f"",
        f"# HELP recsys_cache_hit_rate Cache hit rate",
        f"# TYPE recsys_cache_hit_rate gauge",
        f"recsys_cache_hit_rate {stats['cache_hit_rate']:.4f}",
        f"",
    ]

    for endpoint, count in stats["requests_by_endpoint"].items():
        lines.append(
            f'recsys_requests_by_endpoint{{path="{endpoint}"}} {count}'
        )

    return "\n".join(lines)


@app.get("/fairness/dashboard")
async def fairness_dashboard():
    """Return current exposure distribution statistics."""
    if not _exposure_counts:
        return {
            "status": "no data",
            "message": "No recommendations served yet",
        }

    n_advertisers = engine.n_advertisers if engine.ready else 5000
    counts_arr = np.zeros(n_advertisers, dtype=np.int64)
    for aid, count in _exposure_counts.items():
        if 0 <= aid < n_advertisers:
            counts_arr[aid] = count

    from src.fairness.metrics import compute_all_fairness_metrics

    fairness = compute_all_fairness_metrics(counts_arr)

    # Top-10 most exposed advertisers
    top_10_idx = np.argsort(counts_arr)[-10:][::-1]
    top_10 = [
        {"advertiser_id": int(idx), "exposure_count": int(counts_arr[idx])}
        for idx in top_10_idx
        if counts_arr[idx] > 0
    ]

    total_exp = int(counts_arr.sum())
    n_active = int((counts_arr > 0).sum())

    return {
        "total_recommendations_served": _total_requests_served,
        "total_ad_exposures": total_exp,
        "unique_advertisers_exposed": n_active,
        "fairness_metrics": fairness,
        "top_10_advertisers": top_10,
    }
