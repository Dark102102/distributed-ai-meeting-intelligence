"""Shared Redis connection (the same Redis also serves as the Celery broker)."""

from __future__ import annotations

import redis

from meetflow.config import get_settings

_client: redis.Redis | None = None


def get_redis() -> redis.Redis:
    global _client
    if _client is None:
        _client = redis.Redis.from_url(
            get_settings().redis_url,
            decode_responses=True,
            socket_timeout=5,
            socket_connect_timeout=5,
            health_check_interval=30,
        )
    return _client


def set_redis(client: redis.Redis | None) -> None:
    """Replace the client (tests use fakeredis; forked workers reset to None)."""
    global _client
    _client = client
