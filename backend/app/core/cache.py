"""Redis cache for prediction results."""

import json
import time

from loguru import logger
from redis.asyncio import Redis
from redis.asyncio.retry import Retry
from redis.backoff import NoBackoff

from backend.app.core.config import settings

_redis: Redis | None = None

DEFAULT_TTL = 3600  # 1 hour
RETRY_AFTER = 60  # seconds the cache is left alone after a failure, so later requests do not wait on it

_skip_until = 0.0


async def get_redis() -> Redis:
    """Get or create the Redis connection."""
    global _redis
    if _redis is None:
        _redis = Redis.from_url(
            settings.redis_url,
            decode_responses=True,
            socket_connect_timeout=0.5,
            socket_timeout=1,
            retry=Retry(NoBackoff(), 0),
        )
    return _redis


async def close_redis():
    """Close the Redis connection."""
    global _redis
    if _redis is not None:
        await _redis.close()
        _redis = None
        logger.info("Redis connection closed")


def _failed(action: str, error: Exception):
    global _skip_until
    _skip_until = time.monotonic() + RETRY_AFTER
    logger.warning(f"Cache {action} failed, skipping the cache for {RETRY_AFTER} s: {error}")


async def cache_prediction(key: str, data: dict, ttl: int = DEFAULT_TTL):
    """Cache a prediction result."""
    if time.monotonic() < _skip_until:
        return
    try:
        redis = await get_redis()
        await redis.setex(f"pred:{key}", ttl, json.dumps(data))
    except Exception as e:
        _failed("write", e)


async def get_cached_prediction(key: str) -> dict | None:
    """Retrieve a cached prediction."""
    if time.monotonic() < _skip_until:
        return None
    try:
        redis = await get_redis()
        raw = await redis.get(f"pred:{key}")
        if raw:
            return json.loads(raw)
    except Exception as e:
        _failed("read", e)
    return None
