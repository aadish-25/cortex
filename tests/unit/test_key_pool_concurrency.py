"""
Unit tests for KeyPool async mutex protection under concurrent rotations (Task 10).
"""
import asyncio
import pytest

from backend.services.orchestration.llm_service import KeyPool


class TestKeyPoolConcurrency:
    """Verifies KeyPool serializes concurrent reads and permanent removals safely."""

    @pytest.mark.asyncio
    async def test_concurrent_rotate_and_permanent_blacklist_is_race_free(self):
        pool = KeyPool("Groq", "k1,k2,k3,k4,k5,k6")

        async def worker(idx: int):
            key = await pool.get_current_key()
            await asyncio.sleep(0)  # yield to interleave coroutines
            is_perm = idx % 2 == 0 and idx < 4
            rotated = await pool.rotate_key(failed_key=f"k{(idx % 6) + 1}", is_permanent=is_perm)
            return key, rotated

        results = await asyncio.gather(*(worker(i) for i in range(24)))
        assert len(results) == 24
        # k1 (idx=0) and k3 (idx=2) were permanently blacklisted without ValueError / IndexError
        assert "k1" in pool.dead_keys
        assert "k3" in pool.dead_keys
        assert "k1" not in pool.valid_keys
        assert "k3" not in pool.valid_keys
        current = await pool.get_current_key()
        assert current in pool.valid_keys

    @pytest.mark.asyncio
    async def test_exhausting_all_keys_returns_none_cleanly(self):
        pool = KeyPool("OpenRouter", "a1,a2")
        await asyncio.gather(
            pool.rotate_key(failed_key="a1", is_permanent=True),
            pool.rotate_key(failed_key="a2", is_permanent=True),
            pool.rotate_key(failed_key="a1", is_permanent=True),
        )
        assert not pool.has_keys()
        assert await pool.get_current_key() is None
