"""Redis-backed cache service and shared client."""

from __future__ import annotations

import json
import os
from typing import Any, Optional

try:
    import redis.asyncio as redis  # type: ignore
except Exception:  # pragma: no cover - redis is optional in some environments
    redis = None  # type: ignore

_redis_client: Optional["redis.Redis"] = None


async def get_redis_client() -> Optional["redis.Redis"]:
    """Return a shared async Redis client, or None if unavailable.

    This function fails open: if Redis is not installed or not reachable,
    callers should behave as if no cache is configured.
    """
    global _redis_client

    if redis is None:
        return None

    if _redis_client is not None:
        return _redis_client

    host = os.getenv("REDIS_HOST", "localhost")
    port = int(os.getenv("REDIS_PORT", "6379"))
    db = int(os.getenv("REDIS_DB", "0"))

    client = redis.Redis(host=host, port=port, db=db, decode_responses=True)
    try:
        await client.ping()
    except Exception:
        return None

    _redis_client = client
    return _redis_client


class CacheService:
    """High-level JSON cache and counter helpers."""

    async def get_json(self, key: str) -> Optional[Any]:
        client = await get_redis_client()
        if client is None:
            return None
        try:
            raw = await client.get(key)
            if raw is None:
                return None
            return json.loads(raw)
        except Exception:
            return None

    async def set_json(self, key: str, value: Any, ttl_seconds: Optional[int] = None) -> None:
        client = await get_redis_client()
        if client is None:
            return
        try:
            raw = json.dumps(value)
            if ttl_seconds is not None and ttl_seconds > 0:
                await client.setex(key, ttl_seconds, raw)
            else:
                await client.set(key, raw)
        except Exception:
            # Fail open on cache errors
            return

    async def incr(self, key: str, ttl_seconds: Optional[int] = None) -> Optional[int]:
        """Increment a counter and optionally set TTL; returns new value or None on error."""
        client = await get_redis_client()
        if client is None:
            return None
        try:
            value = await client.incr(key)
            if ttl_seconds is not None and ttl_seconds > 0:
                await client.expire(key, ttl_seconds)
            return int(value)
        except Exception:
            return None

