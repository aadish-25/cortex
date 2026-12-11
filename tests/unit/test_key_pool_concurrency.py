"""
Unit tests for KeyPool async mutex protection under concurrent rotations (Task 10).
"""
import asyncio
import pytest

from backend.services.orchestration.llm_service import KeyPool


async def best_key(pool: KeyPool):
    """The key the pool would try next (KeyPool has no public getter; the gateway iterates keys itself)."""
    async with pool._lock:
        if not pool.valid_keys:
            return None
        return pool.valid_keys[pool._pick_best_index_unlocked()]


class TestKeyPoolConcurrency:
    """Verifies KeyPool serializes concurrent reads and permanent removals safely."""

    @pytest.mark.asyncio
    async def test_concurrent_rotate_and_permanent_blacklist_is_race_free(self):
        pool = KeyPool("Groq", "k1,k2,k3,k4,k5,k6")

        async def worker(idx: int):
            key = await best_key(pool)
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
        current = await best_key(pool)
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
        assert await best_key(pool) is None

    @pytest.mark.asyncio
    async def test_failed_keys_demote_to_back_and_healthy_key_stays_first(self):
        pool = KeyPool("Groq", "bad1,bad2,good3")
        assert await best_key(pool) == "bad1"

        await pool.rotate_key(failed_key="bad1", is_permanent=False, cooldown_seconds=120.0)
        assert await best_key(pool) == "bad2"

        await pool.rotate_key(failed_key="bad2", is_permanent=False, cooldown_seconds=120.0)
        assert await best_key(pool) == "good3"

        await pool.mark_success("good3")
        # Future callers must stay on healthy good3 instead of retrying bad1/bad2 first
        assert pool.valid_keys[0] == "good3"
        assert await best_key(pool) == "good3"

    @pytest.mark.asyncio
    async def test_has_ready_key_tracks_cooldown_state(self):
        pool = KeyPool("Groq", "k1,k2")
        assert await pool.has_ready_key() is True

        await pool.rotate_key(failed_key="k1", is_permanent=False, cooldown_seconds=60.0)
        assert await pool.has_ready_key() is True

        await pool.rotate_key(failed_key="k2", is_permanent=False, cooldown_seconds=60.0)
        assert await pool.has_ready_key() is False

    @pytest.mark.asyncio
    async def test_structured_json_schema_glitch_rescues_without_demoting_healthy_key(self):
        from unittest.mock import AsyncMock, MagicMock, patch
        from pydantic import BaseModel
        from backend.services.orchestration.llm_service import LLMService

        class _SampleSchema(BaseModel):
            answer: str

        svc = LLMService()
        svc.groq_pool = KeyPool("Groq", "healthy_key_1,backup_key_2")
        svc.openrouter_pool = KeyPool("OpenRouter", "")
        svc.gemini_pool = KeyPool("Gemini", "")

        ok_resp = MagicMock()
        ok_resp.usage = MagicMock(prompt_tokens=10, completion_tokens=5)
        ok_resp.choices = [MagicMock(message=MagicMock(content='{"answer": "ok"}'))]

        mock_acompletion = AsyncMock(
            side_effect=[
                RuntimeError("litellm.BadRequestError: json_validate_failed"),
                ok_resp,
            ]
        )

        with patch("backend.services.orchestration.llm_service.litellm.acompletion", mock_acompletion), \
             patch("backend.services.orchestration.llm_service.rate_limiter.acquire", new=AsyncMock()), \
             patch("backend.services.orchestration.llm_service.cost_tracker.record_usage", new=AsyncMock()):
            res = await svc.generate_structured("test", _SampleSchema, system_prompt="sys")

        assert res is not None and res.answer == "ok"
        assert mock_acompletion.await_count == 2
        assert svc.groq_pool.valid_keys[0] == "healthy_key_1"

    @pytest.mark.asyncio
    async def test_rate_limit_rotates_to_ready_key_before_global_provider_lock(self):
        from unittest.mock import AsyncMock, MagicMock, patch
        from backend.services.orchestration.llm_service import LLMService

        svc = LLMService()
        svc.groq_pool = KeyPool("Groq", "org1_key,org2_key")
        rl_spy = AsyncMock()

        with patch("backend.services.orchestration.llm_service.rate_limiter.handle_upstream_rate_limit", rl_spy), \
             patch("backend.services.orchestration.llm_service.log_llm_interaction"):
            # Key 1 hits 429 while org2_key is still ready -> must rotate, NOT trigger global provider lock
            await svc._handle_key_failure(
                provider_name="groq",
                pool=svc.groq_pool,
                active_key="org1_key",
                key_mask="org1...",
                target_model="groq/test",
                prompt="hi",
                system_prompt=None,
                latency_ms=10.0,
                exc=RuntimeError("429 Rate limit reached"),
                caller="test",
            )
            rl_spy.assert_not_awaited()
            assert await best_key(svc.groq_pool) == "org2_key"

            # Now org2_key also hits 429 -> zero ready keys left -> triggers provider rate limit pause
            await svc._handle_key_failure(
                provider_name="groq",
                pool=svc.groq_pool,
                active_key="org2_key",
                key_mask="org2...",
                target_model="groq/test",
                prompt="hi",
                system_prompt=None,
                latency_ms=10.0,
                exc=RuntimeError("429 Rate limit reached"),
                caller="test",
            )
            rl_spy.assert_awaited_once()
