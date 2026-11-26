import asyncio
import json
import logging
import os
import re
import time
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple, Type, TypeVar, cast
import uuid

from pydantic import BaseModel
import litellm
from litellm import ModelResponse
from sqlalchemy.ext.asyncio import AsyncSession

from backend.core.config import settings
from backend.core.logging_config import log_llm_interaction, setup_logging
from backend.core.rate_limiter import rate_limiter
from backend.services.orchestration.cost_tracker import cost_tracker

logger = logging.getLogger(__name__)

# Ensure logging handlers are active
setup_logging()

T = TypeVar("T", bound=BaseModel)


class KeyPool:
    """
    Manages an in-memory round-robin pool of API keys for a specific provider.
    Automatically rotates keys upon rate limits (429) or failures, and blacklists
    permanently invalid keys (:NOTWORKING).
    """

    def __init__(self, provider_name: str, raw_keys_str: str, single_fallback_key: str = "") -> None:
        self.provider_name = provider_name
        self._lock = asyncio.Lock()
        self._current_idx = 0
        self.valid_keys: List[str] = []
        self.dead_keys: set[str] = set()

        # Parse keys from comma-separated string, stripping any surrounding quotes
        raw_list = [k.strip(' "\'') for k in raw_keys_str.split(",") if k.strip(' "\'')]
        if not raw_list and single_fallback_key:
            raw_list = [single_fallback_key.strip(' "\'')]

        for item in raw_list:
            if item.endswith(":NOTWORKING"):
                clean = item.replace(":NOTWORKING", "").strip()
                self.dead_keys.add(clean)
            else:
                self.valid_keys.append(item)

    def has_keys(self) -> bool:
        return len(self.valid_keys) > 0

    async def get_current_key(self) -> Optional[str]:
        async with self._lock:
            if not self.valid_keys:
                return None
            return self.valid_keys[self._current_idx % len(self.valid_keys)]

    async def rotate_key(self, failed_key: Optional[str] = None, is_permanent: bool = False) -> Optional[str]:
        """Atomically rotates to the next available key in the pool under async mutex."""
        async with self._lock:
            if failed_key and is_permanent:
                logger.warning("[%s] Marking key %s... as NOTWORKING", self.provider_name, failed_key[:8])
                self.dead_keys.add(failed_key)
                if failed_key in self.valid_keys:
                    self.valid_keys.remove(failed_key)

            if not self.valid_keys:
                logger.error("[%s] All API keys in pool exhausted or dead!", self.provider_name)
                return None

            self._current_idx = (self._current_idx + 1) % len(self.valid_keys)
            new_key = self.valid_keys[self._current_idx]
            logger.info("[%s] Rotated to next key (active pool size=%d)", self.provider_name, len(self.valid_keys))
            return new_key

    async def pool_size(self) -> int:
        async with self._lock:
            return len(self.valid_keys)


class LLMService:
    """
    High-availability, multi-provider LLM gateway powered by LiteLLM.
    Strict Priority Cascade:
        1. Groq (Fastest inference & low latency)
        2. OpenRouter (Multi-model free tier backup)
        3. Gemini (Google AI Studio fallback)

    Includes automatic in-memory key rotation and zero-downtime failovers.
    """

    def __init__(self) -> None:
        # Suppress noisy telemetry
        os.environ["LITELLM_TELEMETRY"] = "False"

        # Initialize Key Pools per provider
        self.groq_pool = KeyPool("Groq", settings.GROQ_API_KEYS, settings.GROQ_API_KEY)
        self.openrouter_pool = KeyPool("OpenRouter", settings.OPENROUTER_API_KEYS, settings.OPENROUTER_API_KEY)
        self.gemini_pool = KeyPool("Gemini", settings.GEMINI_API_KEYS, settings.GEMINI_API_KEY)

    def is_configured(self) -> bool:
        """Returns True if at least one provider has active keys."""
        return self.groq_pool.has_keys() or self.openrouter_pool.has_keys() or self.gemini_pool.has_keys()

    def _get_provider_cascade(self) -> List[Tuple[str, KeyPool, List[str]]]:
        """
        Returns the ordered priority cascade:
        1. Groq models (groq/qwen/qwen3.8-27b, groq/openai/gpt-oss-120b)
        2. OpenRouter :free models (nemotron-3.5-lightning:free, particle-1:free, ling-3.2-flash:free)
        3. Gemini models as last resort (gemini-3-flash-preview, gemini-flash-latest)
        Each tuple contains (provider_name, key_pool, model_list).
        """
        return [
            ("groq", self.groq_pool, settings.GROQ_MODELS),
            ("openrouter", self.openrouter_pool, settings.OPENROUTER_FREE_MODELS),
            ("gemini", self.gemini_pool, settings.GEMINI_MODELS),
        ]

    async def generate_text(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.2,
        user_id: Optional[uuid.UUID] = None,
        session: Optional[AsyncSession] = None,
    ) -> str:
        """
        Executes text generation cascading through Groq -> OpenRouter -> Gemini.
        Rotates keys on rate limit (429) and fails over seamlessly.
        Tracks token consumption and equivalent commercial cost.
        """
        if not self.is_configured():
            logger.warning("No LLM API keys configured. LLM text generation unavailable.")
            return ""

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        cascade = self._get_provider_cascade()

        for provider_name, pool, provider_models in cascade:
            if not pool.has_keys():
                continue

            if model and model.startswith(f"{provider_name}/"):
                models_to_try = [model] + [m for m in provider_models if m != model]
            else:
                models_to_try = list(provider_models)

            provider_succeeded = False
            for target_model in models_to_try:
                max_attempts = await pool.pool_size()

                for _ in range(max_attempts):
                    active_key = await pool.get_current_key()
                    if not active_key:
                        break

                    key_mask = f"{active_key[:8]}...{active_key[-4:]}" if len(active_key) > 12 else active_key[:6] + "..."
                    start_t = time.perf_counter()

                    # Acquire rate-limiter token for this provider before dispatching request
                    await rate_limiter.acquire(provider_name)

                    try:
                        raw_response = await litellm.acompletion(
                            model=target_model,
                            messages=messages,
                            api_key=active_key,
                            temperature=temperature,
                            timeout=20.0,
                        )
                        latency_ms = (time.perf_counter() - start_t) * 1000
                        response = cast(ModelResponse, raw_response)

                        # Track token consumption and commercial value
                        usage = getattr(response, "usage", None)
                        p_tok = getattr(usage, "prompt_tokens", 0) or 0
                        c_tok = getattr(usage, "completion_tokens", 0) or 0
                        cost_calc = cost_tracker.calculate_cost(target_model, p_tok, c_tok, is_free_tier=True)

                        try:
                            await cost_tracker.record_usage(
                                provider=provider_name,
                                model=target_model,
                                prompt_tokens=p_tok,
                                completion_tokens=c_tok,
                                user_id=user_id,
                                is_free_tier=True,
                                session=session,
                            )
                        except Exception as cost_err:
                            logger.warning("Failed to record token usage metrics: %s", cost_err)

                        choice = response.choices[0]
                        content = getattr(choice.message, "content", "") or ""

                        # Log to dedicated test/general LLM interaction log file
                        log_llm_interaction(
                            provider=provider_name,
                            model=target_model,
                            user_prompt=prompt,
                            response_content=content.strip(),
                            system_prompt=system_prompt,
                            api_key_masked=key_mask,
                            prompt_tokens=p_tok,
                            completion_tokens=c_tok,
                            latency_ms=latency_ms,
                            status="SUCCESS (HTTP 200)",
                            caller="generate_text",
                            estimated_cost=cost_calc.cost,
                            transparency_badge=cost_calc.transparency_badge.value,
                        )

                        return content.strip()
                    except Exception as exc:
                        latency_ms = (time.perf_counter() - start_t) * 1000
                        err_str = str(exc).lower()
                        is_perm = any(code in err_str for code in ["401", "403", "unauthorized", "invalid_api_key"])

                        log_llm_interaction(
                            provider=provider_name,
                            model=target_model,
                            user_prompt=prompt,
                            response_content=f"Error: {exc}",
                            system_prompt=system_prompt,
                            api_key_masked=key_mask,
                            latency_ms=latency_ms,
                            status=f"FAILED ({type(exc).__name__})",
                            caller="generate_text",
                        )
                        logger.warning(
                            "[%s] Key failed (%s) on model %s. Attempting key rotation.",
                            provider_name,
                            "Permanent Auth Error" if is_perm else "Rate Limit / Provider Error",
                            target_model,
                        )
                        if "429" in err_str or "rate limit" in err_str or "rate_limit" in err_str:
                            headers = getattr(exc, "headers", None)
                            await rate_limiter.handle_upstream_rate_limit(provider_name, headers=headers)
                        await pool.rotate_key(failed_key=active_key, is_permanent=is_perm)

                logger.warning("[%s] Model %s failed across all keys. Trying next provider model.", provider_name, target_model)

            logger.warning("[%s] All models exhausted for %s. Cascading to next provider.", provider_name, provider_name)

        raise RuntimeError("All configured LLM providers (Groq, OpenRouter, Gemini) failed.")

    async def generate_stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        messages: Optional[List[Dict[str, str]]] = None,
        model: Optional[str] = None,
        temperature: float = 0.2,
        user_id: Optional[uuid.UUID] = None,
        session: Optional[AsyncSession] = None,
    ) -> AsyncIterator[str]:
        """
        Executes streaming text generation cascading through Groq -> OpenRouter -> Gemini.
        Yields token deltas as they arrive from the upstream LLM.
        Tracks token consumption and records commercial cost upon stream completion.
        """
        if not self.is_configured():
            logger.warning("No LLM API keys configured. LLM streaming unavailable.")
            return

        formatted_messages = list(messages) if messages is not None else []
        if not formatted_messages:
            if system_prompt:
                formatted_messages.append({"role": "system", "content": system_prompt})
            formatted_messages.append({"role": "user", "content": prompt})

        cascade = self._get_provider_cascade()

        for provider_name, pool, provider_models in cascade:
            if not pool.has_keys():
                continue

            if model and model.startswith(f"{provider_name}/"):
                models_to_try = [model] + [m for m in provider_models if m != model]
            else:
                models_to_try = list(provider_models)

            for target_model in models_to_try:
                max_attempts = await pool.pool_size()

                for _ in range(max_attempts):
                    active_key = await pool.get_current_key()
                    if not active_key:
                        break

                    key_mask = f"{active_key[:8]}...{active_key[-4:]}" if len(active_key) > 12 else active_key[:6] + "..."
                    start_t = time.perf_counter()

                    await rate_limiter.acquire(provider_name)

                    try:
                        stream_resp = await litellm.acompletion(
                            model=target_model,
                            messages=formatted_messages,
                            api_key=active_key,
                            temperature=temperature,
                            stream=True,
                            timeout=30.0,
                        )

                        collected_tokens: List[str] = []
                        async for chunk in stream_resp:
                            choices = getattr(chunk, "choices", None)
                            if choices:
                                delta = getattr(choices[0], "delta", None)
                                content = getattr(delta, "content", "") or ""
                                if content:
                                    collected_tokens.append(content)
                                    yield content

                        latency_ms = (time.perf_counter() - start_t) * 1000
                        full_content = "".join(collected_tokens)
                        from backend.services.orchestration.memory_service import estimate_token_count
                        p_tok = sum(estimate_token_count(m.get("content", "")) for m in formatted_messages)
                        c_tok = estimate_token_count(full_content)
                        cost_calc = cost_tracker.calculate_cost(target_model, p_tok, c_tok, is_free_tier=True)

                        try:
                            await cost_tracker.record_usage(
                                provider=provider_name,
                                model=target_model,
                                prompt_tokens=p_tok,
                                completion_tokens=c_tok,
                                user_id=user_id,
                                is_free_tier=True,
                                session=session,
                            )
                        except Exception as cost_err:
                            logger.warning("Failed to record streaming token usage metrics: %s", cost_err)

                        log_llm_interaction(
                            provider=provider_name,
                            model=target_model,
                            user_prompt=prompt,
                            response_content=full_content.strip(),
                            system_prompt=system_prompt,
                            api_key_masked=key_mask,
                            prompt_tokens=p_tok,
                            completion_tokens=c_tok,
                            latency_ms=latency_ms,
                            status="SUCCESS (STREAMED 200)",
                            caller="generate_stream",
                            estimated_cost=cost_calc.cost,
                            transparency_badge=cost_calc.transparency_badge.value,
                        )
                        return

                    except Exception as exc:
                        latency_ms = (time.perf_counter() - start_t) * 1000
                        err_str = str(exc).lower()
                        is_perm = any(code in err_str for code in ["401", "403", "unauthorized", "invalid_api_key"])

                        log_llm_interaction(
                            provider=provider_name,
                            model=target_model,
                            user_prompt=prompt,
                            response_content=f"Stream Error: {exc}",
                            system_prompt=system_prompt,
                            api_key_masked=key_mask,
                            latency_ms=latency_ms,
                            status=f"FAILED ({type(exc).__name__})",
                            caller="generate_stream",
                        )
                        logger.warning(
                            "[%s] Stream key failed (%s) on model %s. Attempting key rotation.",
                            provider_name,
                            "Permanent Auth Error" if is_perm else "Rate Limit / Provider Error",
                            target_model,
                        )
                        if "429" in err_str or "rate limit" in err_str or "rate_limit" in err_str:
                            headers = getattr(exc, "headers", None)
                            await rate_limiter.handle_upstream_rate_limit(provider_name, headers=headers)
                        await pool.rotate_key(failed_key=active_key, is_permanent=is_perm)

                logger.warning("[%s] Model %s stream failed across all keys. Trying next candidate model.", provider_name, target_model)

            logger.warning("[%s] All stream models exhausted for %s. Cascading to next provider.", provider_name, provider_name)

        raise RuntimeError("All configured LLM providers failed to stream response.")

    async def generate_structured(
        self,
        prompt: str,
        response_model: Type[T],
        system_prompt: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.0,
        user_id: Optional[uuid.UUID] = None,
        session: Optional[AsyncSession] = None,
    ) -> Optional[T]:
        """
        Executes schema-constrained structured output cascading through Groq -> OpenRouter -> Gemini.
        Guarantees that the returned object is a strictly validated instance of response_model.
        Tracks token consumption and equivalent commercial cost.
        """
        if not self.is_configured():
            logger.warning("No LLM API keys configured. Structured generation unavailable.")
            return None

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        cascade = self._get_provider_cascade()

        for provider_name, pool, provider_models in cascade:
            if not pool.has_keys():
                continue

            if model and model.startswith(f"{provider_name}/"):
                models_to_try = [model] + [m for m in provider_models if m != model]
            else:
                models_to_try = list(provider_models)

            for target_model in models_to_try:
                max_attempts = await pool.pool_size()

                for _ in range(max_attempts):
                    active_key = await pool.get_current_key()
                    if not active_key:
                        break

                    key_mask = f"{active_key[:8]}...{active_key[-4:]}" if len(active_key) > 12 else active_key[:6] + "..."
                    start_t = time.perf_counter()

                    # Acquire rate-limiter token for this provider before dispatching structured request
                    await rate_limiter.acquire(provider_name)

                    try:
                        raw_response = await litellm.acompletion(
                            model=target_model,
                            messages=messages,
                            api_key=active_key,
                            response_format=response_model,
                            temperature=temperature,
                            timeout=20.0,
                        )
                        latency_ms = (time.perf_counter() - start_t) * 1000
                        response = cast(ModelResponse, raw_response)

                        # Track token consumption and commercial value
                        usage = getattr(response, "usage", None)
                        p_tok = getattr(usage, "prompt_tokens", 0) or 0
                        c_tok = getattr(usage, "completion_tokens", 0) or 0
                        cost_calc = cost_tracker.calculate_cost(target_model, p_tok, c_tok, is_free_tier=True)

                        try:
                            await cost_tracker.record_usage(
                                provider=provider_name,
                                model=target_model,
                                prompt_tokens=p_tok,
                                completion_tokens=c_tok,
                                user_id=user_id,
                                is_free_tier=True,
                                session=session,
                            )
                        except Exception as cost_err:
                            logger.warning("Failed to record structured token usage metrics: %s", cost_err)

                        choice = response.choices[0]
                        raw_content = getattr(choice.message, "content", "") or "{}"
                        raw_content_clean = raw_content.strip()

                        if "```" in raw_content_clean:
                            raw_content_clean = re.sub(r"^```(?:json)?\s*\n?|\n?```$", "", raw_content_clean).strip()

                        try:
                            parsed = response_model.model_validate_json(raw_content_clean)
                        except Exception:
                            json_match = re.search(r"(\{.*\})", raw_content_clean, re.DOTALL)
                            if json_match:
                                parsed = response_model.model_validate_json(json_match.group(1))
                            else:
                                raise

                        # Log to dedicated test/general LLM interaction log file
                        log_llm_interaction(
                            provider=provider_name,
                            model=target_model,
                            user_prompt=prompt,
                            response_content=parsed,
                            system_prompt=system_prompt,
                            api_key_masked=key_mask,
                            prompt_tokens=p_tok,
                            completion_tokens=c_tok,
                            latency_ms=latency_ms,
                            status="SUCCESS (HTTP 200)",
                            caller=f"generate_structured<{response_model.__name__}>",
                            estimated_cost=cost_calc.cost,
                            transparency_badge=cost_calc.transparency_badge.value,
                        )

                        return parsed
                    except Exception as exc:
                        latency_ms = (time.perf_counter() - start_t) * 1000
                        err_str = str(exc).lower()
                        is_perm = any(code in err_str for code in ["401", "403", "unauthorized", "invalid_api_key"])

                        log_llm_interaction(
                            provider=provider_name,
                            model=target_model,
                            user_prompt=prompt,
                            response_content=f"Error: {exc}",
                            system_prompt=system_prompt,
                            api_key_masked=key_mask,
                            latency_ms=latency_ms,
                            status=f"FAILED ({type(exc).__name__})",
                            caller=f"generate_structured<{response_model.__name__}>",
                        )
                        logger.warning(
                            "[%s] Structured generation failed with key (%s) on model %s. Rotating key.",
                            provider_name,
                            "Permanent Auth Error" if is_perm else "Error/RateLimit",
                            target_model,
                        )
                        if "429" in err_str or "rate limit" in err_str or "rate_limit" in err_str:
                            headers = getattr(exc, "headers", None)
                            await rate_limiter.handle_upstream_rate_limit(provider_name, headers=headers)
                        await pool.rotate_key(failed_key=active_key, is_permanent=is_perm)

                logger.warning("[%s] Structured model %s exhausted across all keys. Trying next candidate model.", provider_name, target_model)

            logger.warning("[%s] All structured attempts exhausted for %s. Cascading to next provider.", provider_name, provider_name)

        return None


llm_service = LLMService()
