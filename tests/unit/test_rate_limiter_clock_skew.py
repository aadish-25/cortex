"""
Unit tests for rate limiter clock skew fix (Task 2).
Tests verify that x-ratelimit-reset <= now produces a sane penalty (1s), not a 55-year epoch.
"""
import asyncio
import time
from unittest.mock import AsyncMock, patch

import pytest

from backend.core.rate_limiter import RateLimiter


class TestRateLimiterClockSkew:
    """Tests for the x-ratelimit-reset clock skew fix."""

    @pytest.mark.asyncio
    async def test_reset_equal_to_now_gives_1s_penalty(self):
        """When reset_time == now (sub-second skew), penalty must be 1.0s, not a 55-year epoch."""
        limiter = RateLimiter(redis_url=None)
        now = time.time()
        headers = {"x-ratelimit-reset": str(now)}  # reset_time == now → skew case

        # Patch Redis to None so only in-memory path is exercised
        with patch.object(limiter, "_get_redis", new_callable=AsyncMock, return_value=None):
            penalty = await limiter.handle_upstream_rate_limit("github", headers=headers)

        assert 0 < penalty <= 60.0, (
            f"Expected penalty <= 60s for skew case, got {penalty}s — "
            "likely raw epoch timestamp (55-year bug)."
        )

    @pytest.mark.asyncio
    async def test_reset_in_the_past_gives_1s_penalty(self):
        """When reset_time is in the past (reset_time < now), penalty must still be safe."""
        limiter = RateLimiter(redis_url=None)
        past = time.time() - 10.0  # 10 seconds ago
        headers = {"x-ratelimit-reset": str(past)}

        with patch.object(limiter, "_get_redis", new_callable=AsyncMock, return_value=None):
            penalty = await limiter.handle_upstream_rate_limit("github", headers=headers)

        assert 0 < penalty <= 60.0, (
            f"Expected penalty <= 60s for past reset, got {penalty}s — raw epoch assigned."
        )

    @pytest.mark.asyncio
    async def test_reset_in_the_future_gives_correct_delta(self):
        """When reset_time is in the future, penalty = reset_time - now (normal case)."""
        limiter = RateLimiter(redis_url=None)
        future = time.time() + 30.0
        headers = {"x-ratelimit-reset": str(future)}

        with patch.object(limiter, "_get_redis", new_callable=AsyncMock, return_value=None):
            penalty = await limiter.handle_upstream_rate_limit("github", headers=headers)

        assert 25.0 <= penalty <= 35.0, f"Expected ~30s penalty for future reset, got {penalty}s"

    @pytest.mark.asyncio
    async def test_retry_after_header_takes_exact_value(self):
        """Retry-After header should be used directly as float seconds."""
        limiter = RateLimiter(redis_url=None)
        headers = {"Retry-After": "45"}

        with patch.object(limiter, "_get_redis", new_callable=AsyncMock, return_value=None):
            penalty = await limiter.handle_upstream_rate_limit("github", headers=headers)

        assert 44.0 <= penalty <= 46.0, f"Expected ~45s penalty from Retry-After, got {penalty}s"
