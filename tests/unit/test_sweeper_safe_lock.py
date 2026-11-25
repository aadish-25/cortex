"""
Unit tests for sweeper safe lock (Task 3).
Tests verify:
  1. Owner token prevents lock release by another worker
  2. Fail-closed: sweeper skips when Redis unavailable
  3. Fail-closed: sweeper skips when lock already held
  4. Paginated scroll is used (not single limit=500)
"""
import asyncio
import uuid
from unittest.mock import AsyncMock, MagicMock, patch, call

import pytest

from backend.worker.sweeper import _acquire_lock, _release_lock, _scroll_all_points, run_reconciliation_sweeper


class TestSweeperSafeLock:
    """Tests for the owner-token Redis lock and paginated scroll."""

    @pytest.mark.asyncio
    async def test_acquire_returns_token_string(self):
        """Lock acquisition should return a UUID string token."""
        redis = AsyncMock()
        redis.set = AsyncMock(return_value=True)

        token = await _acquire_lock(redis, "test:lock", 60)

        assert token is not None
        assert len(token) == 36  # UUID4 format
        redis.set.assert_called_once_with("test:lock", token, nx=True, ex=60)

    @pytest.mark.asyncio
    async def test_acquire_returns_none_when_held(self):
        """When lock is already held (set returns None/False), acquire returns None."""
        redis = AsyncMock()
        redis.set = AsyncMock(return_value=None)

        token = await _acquire_lock(redis, "test:lock", 60)
        assert token is None

    @pytest.mark.asyncio
    async def test_release_uses_lua_with_token(self):
        """Release must call eval with the Lua script and owner token."""
        redis = AsyncMock()
        redis.eval = AsyncMock(return_value=1)

        result = await _release_lock(redis, "test:lock", "my-token-123")

        assert result is True
        redis.eval.assert_called_once()
        call_args = redis.eval.call_args
        # Second arg should be "test:lock", third should be the owner token
        assert "test:lock" in call_args[0]
        assert "my-token-123" in call_args[0]

    @pytest.mark.asyncio
    async def test_release_returns_false_when_token_mismatch(self):
        """When Lua script returns 0 (token mismatch), release returns False."""
        redis = AsyncMock()
        redis.eval = AsyncMock(return_value=0)

        result = await _release_lock(redis, "test:lock", "wrong-token")
        assert result is False

    @pytest.mark.asyncio
    async def test_sweeper_skips_when_redis_unavailable(self):
        """When Redis is None, sweeper must skip (fail-closed)."""
        with patch("backend.worker.sweeper.get_redis_client", return_value=None):
            result = await run_reconciliation_sweeper(AsyncMock(), MagicMock())

        assert result["status"] == "SKIPPED"
        assert "Redis" in result["reason"]

    @pytest.mark.asyncio
    async def test_sweeper_skips_when_lock_held(self):
        """When lock is already held by another worker, sweeper must skip."""
        redis = AsyncMock()
        redis.set = AsyncMock(return_value=None)  # lock not acquired

        with patch("backend.worker.sweeper.get_redis_client", return_value=redis):
            result = await run_reconciliation_sweeper(AsyncMock(), MagicMock())

        assert result["status"] == "SKIPPED"
        assert "lock" in result["reason"].lower()

    @pytest.mark.asyncio
    async def test_scroll_all_points_paginates(self):
        """_scroll_all_points must follow next_offset until exhausted."""
        fake_points_1 = [MagicMock(id="p1"), MagicMock(id="p2")]
        fake_points_2 = [MagicMock(id="p3")]

        client = MagicMock()
        # First call returns page 1 with a next_offset; second call returns page 2 with no next_offset
        client.scroll = MagicMock(side_effect=[
            (fake_points_1, "offset-cursor-abc"),
            (fake_points_2, None),
        ])

        points = await _scroll_all_points(client, "test-collection")

        assert len(points) == 3
        assert client.scroll.call_count == 2
        # Second call must include the offset
        second_call_kwargs = client.scroll.call_args_list[1][1]
        assert "offset" in second_call_kwargs
        assert second_call_kwargs["offset"] == "offset-cursor-abc"
