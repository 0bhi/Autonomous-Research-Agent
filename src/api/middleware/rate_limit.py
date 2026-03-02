"""Simple Redis-backed rate limiting middleware.

Limits requests per client IP in a sliding-per-minute window. This is
intentionally conservative and fails open if Redis is unavailable.
"""

from __future__ import annotations

import os
import time
from typing import Callable, Awaitable

from fastapi import Request, HTTPException
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from src.services.cache import CacheService


class RateLimitMiddleware(BaseHTTPMiddleware):
    def __init__(self, app: ASGIApp, requests_per_minute: int | None = None) -> None:
        super().__init__(app)
        env_limit = os.getenv("RATE_LIMIT_REQUESTS_PER_MINUTE")
        self.requests_per_minute = (
            requests_per_minute
            if requests_per_minute is not None
            else int(env_limit) if env_limit else 60
        )
        self.cache = CacheService()

    async def dispatch(self, request: Request, call_next: Callable[[Request], Awaitable[Message]]) -> Message:
        # Skip limiting for health checks and Temporal callbacks
        path = request.url.path
        if path == "/health" or path.startswith("/metrics"):
            return await call_next(request)

        # Disabled via configuration
        if self.requests_per_minute <= 0:
            return await call_next(request)

        client_ip = request.client.host if request.client else "unknown"
        bucket = int(time.time() // 60)
        key = f"rate:{client_ip}:{bucket}"

        count = await self.cache.incr(key, ttl_seconds=60)
        if count is not None and count > self.requests_per_minute:
            raise HTTPException(
                status_code=429,
                detail="Too many requests. Please slow down.",
            )

        return await call_next(request)

