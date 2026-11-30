"""Shared pytest fixtures for Model Armor Gateway unit and integration tests."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator

import httpx
import pytest_asyncio

from app.config import Settings
from app.main import create_app


@pytest_asyncio.fixture
async def client() -> AsyncIterator[httpx.AsyncClient]:
    """Async HTTP client against FastAPI app (uses Redis if TEST_REDIS_URL set, else memory fallback)."""
    redis_url = os.getenv("ARMOR_TEST_REDIS_URL", "redis://127.0.0.1:6399/15")
    settings = Settings(
        redis_url=redis_url,
        redis_fallback_to_memory=True,
        rate_limit_enabled=True,
        rate_limit_requests_per_window=500,
        rate_limit_window_seconds=60,
        strike_lockout_enabled=False,
        cache_enabled=True,
    )
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
            yield ac


@pytest_asyncio.fixture
async def strict_limits_client() -> AsyncIterator[httpx.AsyncClient]:
    """Async HTTP client with tight rate limit (3 req/window) and strike lockout (2 strikes)."""
    redis_url = os.getenv("ARMOR_TEST_REDIS_URL", "redis://127.0.0.1:6399/15")
    settings = Settings(
        redis_url=redis_url,
        redis_fallback_to_memory=True,
        rate_limit_enabled=True,
        rate_limit_requests_per_window=3,
        rate_limit_window_seconds=60,
        strike_lockout_enabled=True,
        strike_threshold=2,
        strike_window_seconds=60,
        strike_lockout_seconds=30,
        cache_enabled=True,
    )
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
            yield ac
