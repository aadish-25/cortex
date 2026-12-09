"""Per-model cooldowns, breaker and recovery in the LLM gateway (no network)."""
import time

import litellm
import pytest

from backend.services.orchestration.model_health import (
    ModelHealthRegistry,
    classify_failure,
    parse_reset_duration,
)


def test_parse_reset_duration_handles_groq_formats():
    assert parse_reset_duration("7.66s") == pytest.approx(7.66)
    assert parse_reset_duration("2m59.56s") == pytest.approx(179.56)
    assert parse_reset_duration("120ms") == pytest.approx(0.12)
    assert parse_reset_duration("12") == 12.0
    assert parse_reset_duration(None) is None
    assert parse_reset_duration("soon") is None


def test_low_remaining_tokens_cools_only_that_key_on_that_model():
    reg = ModelHealthRegistry()
    reg.record_success("m1", "key-a", {"x-ratelimit-remaining-tokens": "300", "x-ratelimit-reset-tokens": "9s"})
    assert reg.ready_keys("m1", ["key-a", "key-b"]) == ["key-b"]
    # A different model has its own Groq budget and stays usable on the same key.
    assert reg.ready_keys("m2", ["key-a"]) == ["key-a"]


def test_rate_limit_uses_retry_after_header():
    reg = ModelHealthRegistry()
    exc = litellm.RateLimitError(message="429 rate limit", llm_provider="groq", model="m1")
    exc.headers = {"retry-after": "4"}
    assert reg.record_failure("m1", "key-a", exc) == "rate_limit"
    assert 3.0 < reg.key_wait("m1", "key-a") <= 4.0


def test_timeouts_open_a_breaker_that_grows_and_closes_on_success():
    reg = ModelHealthRegistry()
    timeout = litellm.Timeout(message="timed out", model="m1", llm_provider="groq")
    reg.record_failure("m1", "key-a", timeout)
    first = reg.model_wait("m1")
    assert first > 0 and reg.ready_keys("m1", ["key-b"]) == []
    reg.record_failure("m1", "key-b", timeout)
    assert reg.model_wait("m1") > first
    reg._models["m1"].until = time.monotonic()  # cooldown over: the model is tried again
    reg.record_success("m1", "key-a", {})
    assert reg.model_wait("m1") == 0.0


def test_classify_failure_kinds():
    assert classify_failure(RuntimeError("json_validate_failed: Failed to generate JSON")) == "schema"
    assert classify_failure(RuntimeError("Error code: 401 invalid_api_key")) == "auth"
    assert classify_failure(RuntimeError("This model is unavailable for free")) == "model_gone"


def test_role_routing_orders_models_per_role(monkeypatch):
    from backend.core.config import settings
    from backend.services.orchestration.llm_service import KeyPool, LLMService

    svc = LLMService()
    svc.groq_pool = KeyPool("Groq", "k1")
    svc.openrouter_pool = KeyPool("OpenRouter", "")
    svc.gemini_pool = KeyPool("Gemini", "")
    monkeypatch.setattr(settings, "GROQ_MODELS", ["groq/a", "groq/b", "groq/c"])
    monkeypatch.setattr(settings, "HELPER_MODELS", ["groq/c"])
    monkeypatch.setattr(settings, "LLM_ROLE_ROUTING", True)
    assert [m for _, _, m in svc._ordered_models(None, "helper")] == ["groq/c", "groq/a", "groq/b"]
    monkeypatch.setattr(settings, "LLM_ROLE_ROUTING", False)
    assert [m for _, _, m in svc._ordered_models(None, "helper")] == ["groq/a", "groq/b", "groq/c"]


@pytest.mark.asyncio
async def test_attempts_skip_cooling_model_and_return_to_it_after_recovery(monkeypatch):
    from backend.core.config import settings
    from backend.services.orchestration.llm_service import KeyPool, LLMService
    from backend.services.orchestration.model_health import ModelHealthRegistry

    svc = LLMService()
    svc.health = ModelHealthRegistry()
    svc.groq_pool = KeyPool("Groq", "k1")
    svc.openrouter_pool = KeyPool("OpenRouter", "")
    svc.gemini_pool = KeyPool("Gemini", "")
    monkeypatch.setattr(settings, "GROQ_MODELS", ["groq/primary", "groq/backup"])
    monkeypatch.setattr(settings, "PLANNER_MODELS", ["groq/primary"])

    svc.health._cool_key("groq/primary", "k1", 30, "test")
    first = [a.model async for a in svc._plan_attempts(None, "planner")]
    assert first == ["groq/backup"]

    svc.health._keys.clear()  # cooldown over
    async for attempt in svc._plan_attempts(None, "planner"):
        assert attempt.model == "groq/primary"
        break


@pytest.mark.asyncio
async def test_pinned_model_never_fails_over_and_waits_out_its_cooldown(monkeypatch):
    from backend.core.config import settings
    from backend.services.orchestration import llm_service as llm_mod
    from backend.services.orchestration.llm_service import KeyPool, LLMService
    from backend.services.orchestration.model_health import ModelHealthRegistry

    svc = LLMService()
    svc.health = ModelHealthRegistry()
    svc.groq_pool = KeyPool("Groq", "k1")
    svc.openrouter_pool = KeyPool("OpenRouter", "")
    svc.gemini_pool = KeyPool("Gemini", "")
    monkeypatch.setattr(settings, "GROQ_MODELS", ["groq/primary", "groq/backup"])
    monkeypatch.setattr(settings, "HELPER_MODELS", ["groq/backup"])
    monkeypatch.setattr(settings, "LLM_PIN_MODEL", "groq/primary")
    monkeypatch.setattr(settings, "LLM_PIN_MAX_WAITS", 3)

    # Role routing and an explicit override are both ignored while pinned.
    assert [m for _, _, m in svc._ordered_models("groq/backup", "helper")] == ["groq/primary"]

    slept: list[float] = []

    async def fake_sleep(seconds):
        slept.append(seconds)
        svc.health = ModelHealthRegistry()  # cooldown over

    monkeypatch.setattr(llm_mod.asyncio, "sleep", fake_sleep)
    svc.health._cool_key("groq/primary", "k1", 30, "test")
    attempts = []
    async for a in svc._plan_attempts(None, "helper"):
        attempts.append(a.model)
        break
    assert attempts == ["groq/primary"]
    assert len(slept) == 1
