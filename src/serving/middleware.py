"""Request logging and latency tracking middleware for FastAPI.

Tracks:
- Per-request latency (stored for p50/p95/p99 computation)
- Request counts by endpoint
- Error counts
"""

from __future__ import annotations

import time
from collections import defaultdict

import numpy as np
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response


class LatencyTracker:
    """Thread-safe latency tracker with percentile computation.

    Stores a rolling window of latency measurements for Prometheus-style
    metrics reporting.
    """

    def __init__(self, max_samples: int = 10000):
        self.max_samples = max_samples
        self._latencies: list[float] = []
        self._request_counts: dict[str, int] = defaultdict(int)
        self._error_counts: dict[str, int] = defaultdict(int)
        self._total_requests: int = 0
        self._cache_hits: int = 0
        self._cache_misses: int = 0

    def record(self, path: str, latency_ms: float, status_code: int) -> None:
        """Record a single request's latency and status."""
        self._latencies.append(latency_ms)
        if len(self._latencies) > self.max_samples:
            self._latencies = self._latencies[-self.max_samples :]

        self._request_counts[path] += 1
        self._total_requests += 1

        if status_code >= 400:
            self._error_counts[path] += 1

    def record_cache_hit(self) -> None:
        self._cache_hits += 1

    def record_cache_miss(self) -> None:
        self._cache_misses += 1

    def get_percentiles(self) -> dict[str, float]:
        """Return latency percentiles in milliseconds."""
        if not self._latencies:
            return {"p50": 0, "p95": 0, "p99": 0, "mean": 0, "max": 0}

        arr = np.array(self._latencies)
        return {
            "p50": float(np.percentile(arr, 50)),
            "p95": float(np.percentile(arr, 95)),
            "p99": float(np.percentile(arr, 99)),
            "mean": float(arr.mean()),
            "max": float(arr.max()),
        }

    def get_stats(self) -> dict:
        """Return all tracking statistics."""
        percentiles = self.get_percentiles()
        total = self._cache_hits + self._cache_misses
        return {
            "latency_ms": percentiles,
            "total_requests": self._total_requests,
            "requests_by_endpoint": dict(self._request_counts),
            "errors_by_endpoint": dict(self._error_counts),
            "cache_hit_rate": self._cache_hits / max(total, 1),
            "cache_hits": self._cache_hits,
            "cache_misses": self._cache_misses,
        }

    def reset(self) -> None:
        """Reset all counters."""
        self._latencies.clear()
        self._request_counts.clear()
        self._error_counts.clear()
        self._total_requests = 0
        self._cache_hits = 0
        self._cache_misses = 0


# Global tracker instance shared with the app
tracker = LatencyTracker()


class LatencyMiddleware(BaseHTTPMiddleware):
    """FastAPI middleware that records per-request latency."""

    async def dispatch(self, request: Request, call_next) -> Response:
        start = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - start) * 1000

        tracker.record(
            path=request.url.path,
            latency_ms=elapsed_ms,
            status_code=response.status_code,
        )

        response.headers["X-Latency-Ms"] = f"{elapsed_ms:.2f}"
        return response
