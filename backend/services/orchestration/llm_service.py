import asyncio
from dataclasses import dataclass
import json
import logging
import os
import re
import time
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple, Type, TypeVar, cast
import uuid

from pydantic import BaseModel, ValidationError
import litellm
from litellm import ModelResponse
from litellm.utils import type_to_response_format_param
from sqlalchemy.ext.asyncio import AsyncSession

from backend.core.config import settings
from backend.core.model_catalog import cascade_models, is_free_tier_model
from backend.core.logging_config import log_llm_interaction, setup_logging
from backend.core.rate_limiter import rate_limiter
from backend.core.tokens import estimate_token_count
from backend.services.orchestration.cost_tracker import cost_tracker
from backend.services.orchestration.structured_output import (
    failed_generation_text,
    flat_schema,
    parse_structured_reply,
)
from backend.services.orchestration.model_health import (
    classify_failure,
    headers_from_exception,
    headers_from_response,
    model_health,
)

logger = logging.getLogger(__name__)

# Ensure logging handlers are active
setup_logging()

T = TypeVar("T", bound=BaseModel)


def _is_json_schema_glitch(exc: Exception) -> bool:
    """Returns True when an error reflects model JSON schema failure rather than API key health."""
    if isinstance(exc, (ValidationError, json.JSONDecodeError)):
        return True
    err_str = str(exc).lower()
    return (
        "json_validate_failed" in err_str
        or "failed to generate json" in err_str
        or "failed_generation" in err_str
    )


class KeyPool:
    """
    Manages an in-memory priority-ordered pool of API keys for a specific provider.
    Pushes failing/rate-limited keys to the back with a cooldown timer so subsequent
    requests across users/sessions immediately start on proven healthy keys, while
    blacklisting permanently invalid keys (:NOTWORKING / 401 / 403).
    """

    def __init__(self, provider_name: str, raw_keys_str: str, single_fallback_key: str = "") -> None:
        self.provider_name = provider_name
        self._lock = asyncio.Lock()
        self._current_idx = 0
        self.valid_keys: List[str] = []
        self.dead_keys: set[str] = set()
        self.failure_counts: Dict[str, int] = {}
        self.cooldown_until: Dict[str, float] = {}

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

    def _pick_best_index_unlocked(self) -> int:
        now = time.monotonic()
        for idx, k in enumerate(self.valid_keys):
            if self.cooldown_until.get(k, 0.0) <= now:
                return idx
        # All keys are cooling down: choose the key whose cooldown expires soonest
        return min(range(len(self.valid_keys)), key=lambda i: self.cooldown_until.get(self.valid_keys[i], 0.0))

    async def mark_success(self, key: Optional[str]) -> None:
        """Clears failure/cooldown state for a working key and keeps it prioritized at the front."""
        if not key:
            return
        async with self._lock:
            if key not in self.valid_keys:
                return
            self.failure_counts[key] = 0
            self.cooldown_until.pop(key, None)
            if self.valid_keys[0] != key:
                self.valid_keys.remove(key)
                self.valid_keys.insert(0, key)
            self._current_idx = 0

    async def rotate_key(
        self,
        failed_key: Optional[str] = None,
        is_permanent: bool = False,
        cooldown_seconds: float = 90.0,
    ) -> Optional[str]:
        """Atomically demotes a failed key to the back (or blacklists it) and selects the next best key."""
        async with self._lock:
            if failed_key and is_permanent:
                logger.warning("[%s] Marking key %s... as NOTWORKING", self.provider_name, failed_key[:8])
                self.dead_keys.add(failed_key)
                self.failure_counts.pop(failed_key, None)
                self.cooldown_until.pop(failed_key, None)
                if failed_key in self.valid_keys:
                    self.valid_keys.remove(failed_key)
            elif failed_key and failed_key in self.valid_keys:
                self.failure_counts[failed_key] = self.failure_counts.get(failed_key, 0) + 1
                self.cooldown_until[failed_key] = time.monotonic() + max(1.0, cooldown_seconds)
                self.valid_keys.remove(failed_key)
                self.valid_keys.append(failed_key)

            if not self.valid_keys:
                logger.error("[%s] All API keys in pool exhausted or dead!", self.provider_name)
                return None

            self._current_idx = self._pick_best_index_unlocked()
            new_key = self.valid_keys[self._current_idx]
            logger.info(
                "[%s] Deprioritized failed key and switched to active key (pool=%d)",
                self.provider_name,
                len(self.valid_keys),
            )
            return new_key

    async def has_ready_key(self) -> bool:
        """Returns True if at least one active key in the pool is currently off cooldown."""
        async with self._lock:
            now = time.monotonic()
            return any(self.cooldown_until.get(k, 0.0) <= now for k in self.valid_keys)


@dataclass
class _Attempt:
    """One planned call: a model on a specific key."""

    provider: str
    pool: KeyPool
    model: str
    key: str
    can_fail_over: bool

    @property
    def key_mask(self) -> str:
        k = self.key
        return f"{k[:8]}...{k[-4:]}" if len(k) > 12 else k[:6] + "..."


# Call roles. Each role has its own ordered model list, so small helper calls never spend the
# rate-limit budget of the models that plan and write answers.
ROLE_PLANNER = "planner"
ROLE_HELPER = "helper"
ROLE_SYNTHESIS = "synthesis"


def strict_response_format(response_model: Type[BaseModel]) -> Dict[str, Any]:
    """OpenAI-style strict json_schema for a Pydantic model, accepted by Groq's constrained decoding.

    Strict mode needs every property listed in `required` and `additionalProperties: false`
    (LiteLLM's converter does both). `default` is not part of the strict subset, so it is removed;
    Pydantic still applies defaults when it validates the reply.
    """
    fmt = type_to_response_format_param(response_model)
    if not isinstance(fmt, dict):
        raise TypeError(f"Cannot build a JSON schema for {response_model!r}")

    # `title` is noise to the model; `description` is dropped only when the caller's system prompt
    # already explains the fields. Both cost rate-limit tokens on every call.
    drop = {"default", "title"}
    if getattr(response_model, "schema_described_in_prompt", False):
        drop.add("description")

    def _strip(node: Any) -> Any:
        if isinstance(node, list):
            return [_strip(v) for v in node]
        if not isinstance(node, dict):
            return node
        out: Dict[str, Any] = {}
        for k, v in node.items():
            if k in ("properties", "$defs"):
                # keys here are field / definition names, never schema keywords
                out[k] = {name: _strip(sub) for name, sub in v.items()}
            elif k not in drop:
                out[k] = _strip(v)
        return out

    fmt = dict(fmt)
    js = dict(fmt.get("json_schema") or {})
    js["schema"] = _strip(js.get("schema") or {})
    js["strict"] = True
    fmt["json_schema"] = js
    return fmt


def _flat_response_format(response_model: Type[BaseModel]) -> Dict[str, Any]:
    """Non-strict json_schema with the flattened schema: small enough for Qwen to follow, and no
    $defs indirection. Replies are still validated (and repaired) locally."""
    return {
        "type": "json_schema",
        "json_schema": {"name": response_model.__name__, "schema": flat_schema(response_model)},
    }


def _supports_strict_schema(model: str) -> bool:
    return model in settings.LLM_STRICT_SCHEMA_MODELS


def _supports_reasoning_effort(model: str) -> bool:
    return model.startswith("groq/openai/gpt-oss")


class LLMService:
    """
    Multi-provider LLM gateway on LiteLLM (Groq -> Gemini -> OpenRouter free models).

    Every call has a role (planner, helper or synthesis) with its own preferred models. Before each
    attempt the gateway skips any model or key that is cooling down after a rate limit or outage
    (see model_health), so a busy model costs no wasted round trip, and the next call goes back to
    the preferred model as soon as its cooldown ends. A user-facing call only waits when every
    model is cooling, and then only for the shortest cooldown, capped by LLM_MAX_COOLDOWN_WAIT_S.
    """

    def __init__(self) -> None:
        os.environ["LITELLM_TELEMETRY"] = "False"
        self.groq_pool = KeyPool("Groq", settings.GROQ_API_KEYS, settings.GROQ_API_KEY)
        self.openrouter_pool = KeyPool("OpenRouter", settings.OPENROUTER_API_KEYS, settings.OPENROUTER_API_KEY)
        self.gemini_pool = KeyPool("Gemini", settings.GEMINI_API_KEYS, settings.GEMINI_API_KEY)
        self.health = model_health

    def is_configured(self) -> bool:
        """Returns True if at least one provider has active keys."""
        return self.groq_pool.has_keys() or self.openrouter_pool.has_keys() or self.gemini_pool.has_keys()

    def _get_provider_cascade(self) -> List[Tuple[str, KeyPool, List[str]]]:
        """Provider priority order and the models each may serve. Evals override this to pin models.

        OpenRouter's free models come last: they are the slowest (one router call took 18 s there on
        2026-12-18), so they only serve when every Groq and Gemini model is unavailable."""
        return [
            ("groq", self.groq_pool, settings.GROQ_MODELS),
            ("gemini", self.gemini_pool, settings.GEMINI_MODELS),
            ("openrouter", self.openrouter_pool, settings.OPENROUTER_FREE_MODELS),
        ]

    @staticmethod
    def _role_models(role: str) -> List[str]:
        if not settings.LLM_ROLE_ROUTING:
            return []
        return list(
            {
                ROLE_PLANNER: settings.PLANNER_MODELS,
                ROLE_HELPER: settings.HELPER_MODELS,
                ROLE_SYNTHESIS: settings.SYNTHESIS_MODELS,
            }.get(role, [])
        )

    def _ordered_models(self, model: Optional[str], role: str) -> List[Tuple[str, KeyPool, str]]:
        """Models to try, in order: an explicit model, the role's models, then the rest of the cascade."""
        cascade = [(p, pool, m) for p, pool, models in self._get_provider_cascade() if pool.has_keys() for m in models]
        by_model = {m: (p, pool, m) for p, pool, m in cascade}
        if model and model not in by_model and model not in cascade_models():
            logger.warning("Ignoring model override %r: not in the configured provider cascade", model)

        pin = settings.LLM_PIN_MODEL.strip()
        if pin:
            # Evals: every call goes to this one model, whatever the caller or role asks for.
            if pin not in by_model:
                logger.error("LLM_PIN_MODEL %r is not in the configured provider cascade", pin)
                return []
            return [by_model[pin]]

        preferred: List[str] = []
        if model and model in by_model:
            preferred.append(model)
        preferred += [m for m in self._role_models(role) if m in by_model]

        ordered: List[Tuple[str, KeyPool, str]] = []
        seen: set[str] = set()
        for m in preferred:
            if m not in seen:
                ordered.append(by_model[m])
                seen.add(m)
        for p, pool, m in cascade:
            if m not in seen:
                ordered.append((p, pool, m))
                seen.add(m)
        return ordered

    async def _plan_attempts(self, model: Optional[str], role: str) -> AsyncIterator[_Attempt]:
        """Yields (model, key) attempts in order, skipping cooling ones; waits only when none is ready."""
        ordered = self._ordered_models(model, role)
        tried: set[tuple[str, str]] = set()
        waited = 0
        # A pinned model has nowhere else to go, so wait out its cooldowns (and retry its keys)
        # several times instead of giving up after one wait.
        max_waits = settings.LLM_PIN_MAX_WAITS if settings.LLM_PIN_MODEL.strip() else 1
        while ordered:
            progressed = False
            for idx, (provider, pool, m) in enumerate(ordered):
                untried = [k for k in list(pool.valid_keys) if (m, k) not in tried]
                for key in self.health.ready_keys(m, untried):
                    tried.add((m, key))
                    progressed = True
                    yield _Attempt(
                        provider=provider,
                        pool=pool,
                        model=m,
                        key=key,
                        can_fail_over=settings.LLM_FAILOVER_ON_RATE_LIMIT and idx < len(ordered) - 1,
                    )
                    if self.health.model_wait(m) > 0:
                        break  # the call just opened this model's breaker; skip its other keys
            if progressed:
                continue  # rescan: a cooldown may have ended while those attempts ran
            waits = [
                self.health.soonest_wait(m, untried)
                for _, pool, m in ordered
                if (untried := [k for k in pool.valid_keys if (m, k) not in tried])
            ]
            if max_waits > 1 and waited < max_waits and not waits:
                # Pinned: every key was tried and failed; let the soonest cooldown pass, then retry all.
                waits = [self.health.soonest_wait(m, list(pool.valid_keys)) for _, pool, m in ordered]
                tried.clear()
            if not waits or waited >= max_waits:
                return
            failover = settings.LLM_FAILOVER_ON_RATE_LIMIT and max_waits == 1
            cap = settings.LLM_MAX_COOLDOWN_WAIT_S if failover else 120.0
            wait = min(waits)
            if wait > cap:
                logger.error("[LLM] Every model is cooling down (soonest in %.0fs); not waiting.", wait)
                return
            logger.warning("[LLM] Every model is cooling down; waiting %.1fs for the first to recover.", wait)
            await asyncio.sleep(max(wait, 1.0) if max_waits > 1 else wait)
            waited += 1

    async def _acquire_slot(self, attempt: _Attempt) -> bool:
        """Local per-model pacing. Waits briefly when another model can take the call instead."""
        limiter_key = f"{attempt.provider}:{attempt.model}"
        if attempt.can_fail_over:
            acquired = await rate_limiter.acquire(limiter_key, timeout=settings.LLM_RATE_LIMIT_MAX_WAIT_S)
            if not acquired:
                logger.warning("[%s] Local pacing full; trying the next model instead of waiting.", attempt.model)
            return acquired
        await rate_limiter.acquire(limiter_key)
        return True

    def _completion_kwargs(self, attempt: _Attempt, timeout: float) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {"model": attempt.model, "api_key": attempt.key, "timeout": timeout}
        if _supports_reasoning_effort(attempt.model) and settings.LLM_REASONING_EFFORT:
            kwargs["reasoning_effort"] = settings.LLM_REASONING_EFFORT
        return kwargs

    async def _record_usage(
        self,
        attempt: _Attempt,
        p_tok: int,
        c_tok: int,
        user_id: Optional[uuid.UUID],
        session: Optional[AsyncSession],
    ) -> Any:
        free = is_free_tier_model(attempt.model)
        cost_calc = cost_tracker.calculate_cost(attempt.model, p_tok, c_tok, is_free_tier=free)
        try:
            await cost_tracker.record_usage(
                provider=attempt.provider,
                model=attempt.model,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                user_id=user_id,
                is_free_tier=free,
                session=session,
            )
        except Exception as cost_err:
            logger.warning("Failed to record token usage metrics: %s", cost_err)
        return cost_calc

    @staticmethod
    def _usage(response: Any) -> Tuple[int, int, int]:
        usage = getattr(response, "usage", None)
        p_tok = getattr(usage, "prompt_tokens", 0) or 0
        c_tok = getattr(usage, "completion_tokens", 0) or 0
        details = getattr(usage, "prompt_tokens_details", None)
        cached = getattr(details, "cached_tokens", 0) if details is not None else 0
        if isinstance(details, dict):
            cached = details.get("cached_tokens", 0)
        try:
            cached = int(cached or 0)
        except (TypeError, ValueError):
            cached = 0
        return int(p_tok), int(c_tok), cached

    async def _on_success(self, attempt: _Attempt, response: Any = None) -> None:
        self.health.record_success(attempt.model, attempt.key, headers_from_response(response) if response is not None else None)
        await attempt.pool.mark_success(attempt.key)

    async def _on_failure(
        self,
        attempt: _Attempt,
        exc: Exception,
        prompt: str,
        system_prompt: Optional[str],
        latency_ms: float,
        caller: str,
        error_prefix: str = "Error",
    ) -> str:
        kind = self.health.record_failure(attempt.model, attempt.key, exc)
        await self._handle_key_failure(
            provider_name=attempt.provider,
            pool=attempt.pool,
            active_key=attempt.key,
            key_mask=attempt.key_mask,
            target_model=attempt.model,
            prompt=prompt,
            system_prompt=system_prompt,
            latency_ms=latency_ms,
            exc=exc,
            caller=caller,
            error_prefix=error_prefix,
        )
        return kind

    @staticmethod
    async def _handle_key_failure(
        provider_name: str,
        pool: KeyPool,
        active_key: str,
        key_mask: str,
        target_model: str,
        prompt: str,
        system_prompt: Optional[str],
        latency_ms: float,
        exc: Exception,
        caller: str,
        error_prefix: str = "Error",
    ) -> None:
        """Logs the failure, blacklists dead keys, and demotes failing keys within the provider pool."""
        kind = classify_failure(exc)
        log_llm_interaction(
            provider=provider_name,
            model=target_model,
            user_prompt=prompt,
            response_content=f"{error_prefix}: {exc}",
            system_prompt=system_prompt,
            api_key_masked=key_mask,
            latency_ms=latency_ms,
            status=f"FAILED ({type(exc).__name__})",
            caller=caller,
        )
        if kind == "schema" or _is_json_schema_glitch(exc):
            logger.warning("[%s] %s JSON reply rejected on %s; key order kept.", provider_name, caller, target_model)
            return
        if kind in ("timeout", "server", "model_gone"):
            # The model or provider failed, not the key: model_health handles the cooldown.
            logger.warning("[%s] %s %s on %s.", provider_name, caller, kind, target_model)
            return
        is_perm = kind == "auth"
        is_rate_limit = kind == "rate_limit"
        logger.warning(
            "[%s] %s key failed (%s) on model %s. Demoting key to back of pool.",
            provider_name,
            caller,
            "Permanent Auth Error" if is_perm else ("Rate Limit" if is_rate_limit else "Provider Error"),
            target_model,
        )
        await pool.rotate_key(failed_key=active_key, is_permanent=is_perm, cooldown_seconds=60.0 if is_rate_limit else 120.0)
        if is_rate_limit and not await pool.has_ready_key():
            await rate_limiter.handle_upstream_rate_limit(f"{provider_name}:{target_model}", headers=headers_from_exception(exc))

    @staticmethod
    def _build_messages(prompt: str, system_prompt: Optional[str]) -> List[Dict[str, str]]:
        messages: List[Dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        return messages

    def _log_success(
        self,
        attempt: _Attempt,
        prompt: str,
        system_prompt: Optional[str],
        content: Any,
        p_tok: int,
        c_tok: int,
        cached: int,
        latency_ms: float,
        status: str,
        caller: str,
        cost_calc: Any,
    ) -> None:
        if cached:
            status = f"{status} cached={cached}/{p_tok}"
        log_llm_interaction(
            provider=attempt.provider,
            model=attempt.model,
            user_prompt=prompt,
            response_content=content,
            system_prompt=system_prompt,
            api_key_masked=attempt.key_mask,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            latency_ms=latency_ms,
            status=status,
            caller=caller,
            estimated_cost=cost_calc.cost,
            transparency_badge=cost_calc.transparency_badge.value,
        )

    # ---- public API ------------------------------------------------------------------------------
    async def generate_text(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.2,
        user_id: Optional[uuid.UUID] = None,
        session: Optional[AsyncSession] = None,
        role: str = ROLE_HELPER,
    ) -> str:
        """Plain text completion with per-model failover. Raises RuntimeError if every model fails."""
        if not self.is_configured():
            logger.warning("No LLM API keys configured. LLM text generation unavailable.")
            return ""
        messages = self._build_messages(prompt, system_prompt)
        async for attempt in self._plan_attempts(model, role):
            if not await self._acquire_slot(attempt):
                continue
            start_t = time.perf_counter()
            try:
                response = cast(
                    ModelResponse,
                    await litellm.acompletion(
                        messages=messages,
                        temperature=temperature,
                        **self._completion_kwargs(attempt, settings.LLM_TEXT_TIMEOUT_S),
                    ),
                )
                latency_ms = (time.perf_counter() - start_t) * 1000
                p_tok, c_tok, cached = self._usage(response)
                cost_calc = await self._record_usage(attempt, p_tok, c_tok, user_id, session)
                content = (getattr(response.choices[0].message, "content", "") or "").strip()
                self._log_success(attempt, prompt, system_prompt, content, p_tok, c_tok, cached, latency_ms, "SUCCESS (HTTP 200)", "generate_text", cost_calc)
                await self._on_success(attempt, response)
                return content
            except Exception as exc:
                await self._on_failure(attempt, exc, prompt, system_prompt, (time.perf_counter() - start_t) * 1000, "generate_text")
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
        role: str = ROLE_SYNTHESIS,
    ) -> AsyncIterator[str]:
        """
        Streams token deltas. Until the first token arrives a failed or slow model is swapped for the
        next one (first-token timeout LLM_STREAM_FIRST_TOKEN_TIMEOUT_S); after that the stream is
        committed to its model, because tokens already shown cannot be taken back.
        """
        if not self.is_configured():
            logger.warning("No LLM API keys configured. LLM streaming unavailable.")
            return
        formatted_messages = list(messages) if messages is not None else self._build_messages(prompt, system_prompt)

        async for attempt in self._plan_attempts(model, role):
            if not await self._acquire_slot(attempt):
                continue
            start_t = time.perf_counter()
            started = False
            collected: List[str] = []
            try:
                stream_resp = await litellm.acompletion(
                    messages=formatted_messages,
                    temperature=temperature,
                    stream=True,
                    **self._completion_kwargs(attempt, settings.LLM_STREAM_TIMEOUT_S),
                )
                iterator = stream_resp.__aiter__()
                while True:
                    try:
                        if started:
                            chunk = await iterator.__anext__()
                        else:
                            chunk = await asyncio.wait_for(iterator.__anext__(), timeout=settings.LLM_STREAM_FIRST_TOKEN_TIMEOUT_S)
                    except StopAsyncIteration:
                        break
                    except asyncio.TimeoutError as first_token_timeout:
                        raise litellm.Timeout(
                            message=f"No first token within {settings.LLM_STREAM_FIRST_TOKEN_TIMEOUT_S}s",
                            model=attempt.model,
                            llm_provider=attempt.provider,
                        ) from first_token_timeout
                    choices = getattr(chunk, "choices", None)
                    if not choices:
                        continue
                    content = getattr(getattr(choices[0], "delta", None), "content", "") or ""
                    if content:
                        started = True
                        collected.append(content)
                        yield content

                latency_ms = (time.perf_counter() - start_t) * 1000
                full_content = "".join(collected)

                p_tok = sum(estimate_token_count(m.get("content", "")) for m in formatted_messages)
                c_tok = estimate_token_count(full_content)
                cost_calc = await self._record_usage(attempt, p_tok, c_tok, user_id, session)
                self._log_success(attempt, prompt, system_prompt, full_content.strip(), p_tok, c_tok, 0, latency_ms, "SUCCESS (STREAMED 200)", "generate_stream", cost_calc)
                await self._on_success(attempt, stream_resp)
                return
            except Exception as exc:
                await self._on_failure(
                    attempt, exc, prompt, system_prompt, (time.perf_counter() - start_t) * 1000, "generate_stream", error_prefix="Stream Error"
                )
                if started:
                    raise
        raise RuntimeError("All configured LLM providers failed to stream response.")

    async def _invoke_and_parse_structured(
        self,
        attempt: _Attempt,
        messages: List[Dict[str, str]],
        response_model: Type[T],
        response_format: Any,
        temperature: float,
        user_id: Optional[uuid.UUID],
        session: Optional[AsyncSession],
    ) -> Tuple[T, int, int, int, Any, Any]:
        """One structured completion, validated against response_model."""
        response = cast(
            ModelResponse,
            await litellm.acompletion(
                messages=messages,
                response_format=response_format,
                temperature=temperature,
                **self._completion_kwargs(attempt, settings.LLM_STRUCTURED_TIMEOUT_S),
            ),
        )
        p_tok, c_tok, cached = self._usage(response)
        cost_calc = await self._record_usage(attempt, p_tok, c_tok, user_id, session)

        choice = response.choices[0]
        raw_content = (getattr(choice.message, "content", "") or "{}").strip()
        if "```" in raw_content:
            raw_content = re.sub(r"^```(?:json)?\s*\n?|\n?```$", "", raw_content).strip()
        try:
            parsed = response_model.model_validate_json(raw_content)
        except Exception:
            json_match = re.search(r"(\{.*\})", raw_content, re.DOTALL)
            if not json_match:
                raise
            parsed = response_model.model_validate_json(json_match.group(1))
        self._warn_if_all_defaults(parsed, response_model, raw_content, attempt, choice)
        return parsed, p_tok, c_tok, cached, cost_calc, response

    @staticmethod
    def _warn_if_all_defaults(parsed: Any, response_model: Type[BaseModel], raw_content: str, attempt: Any, choice: Any) -> None:
        """A reply that validates but equals the schema defaults carries no decision. Keep what the
        model actually wrote (or that it wrote nothing) so the cause can be seen, not guessed."""
        try:
            is_default = parsed == response_model()
        except Exception:
            return  # the model has required fields, so an all-default reply cannot validate
        if is_default:
            logger.warning(
                "[%s] %s returned a reply equal to the schema defaults. finish_reason=%s raw=%r",
                attempt.model, response_model.__name__, getattr(choice, "finish_reason", None), raw_content[:500],
            )

    @staticmethod
    def _build_json_object_fallback_messages(
        messages: List[Dict[str, str]],
        response_model: Type[T],
    ) -> List[Dict[str, str]]:
        """Appends compact JSON Schema instructions when falling back to json_object mode."""
        schema_json = json.dumps(response_model.model_json_schema(), separators=(",", ":"))
        schema_instruction = f"\nRespond ONLY with a valid JSON object matching this exact JSON Schema: {schema_json}"
        fallback_messages = list(messages)
        if fallback_messages and fallback_messages[0].get("role") == "system":
            fallback_messages[0] = {"role": "system", "content": fallback_messages[0]["content"] + schema_instruction}
        else:
            fallback_messages.insert(0, {"role": "system", "content": schema_instruction.strip()})
        return fallback_messages

    async def generate_structured(
        self,
        prompt: str,
        response_model: Type[T],
        system_prompt: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.0,
        user_id: Optional[uuid.UUID] = None,
        session: Optional[AsyncSession] = None,
        role: str = ROLE_PLANNER,
    ) -> Optional[T]:
        """
        Structured output validated against response_model.

        On Groq models that support it (LLM_STRICT_SCHEMA_MODELS) the request uses strict json_schema,
        so the decoder can only emit JSON that fits the schema. Other models get the schema without
        strict mode; if a reply still fails validation, the same key is retried once in json_object
        mode before moving to the next model. Returns None if every model fails.
        """
        if not self.is_configured():
            logger.warning("No LLM API keys configured. Structured generation unavailable.")
            return None
        messages = self._build_messages(prompt, system_prompt)
        caller = f"generate_structured<{response_model.__name__}>"

        async for attempt in self._plan_attempts(model, role):
            if not await self._acquire_slot(attempt):
                continue
            start_t = time.perf_counter()
            strict = _supports_strict_schema(attempt.model)
            response_format: Any = strict_response_format(response_model) if strict else _flat_response_format(response_model)
            try:
                parsed, p_tok, c_tok, cached, cost_calc, response = await self._invoke_and_parse_structured(
                    attempt, messages, response_model, response_format, temperature, user_id, session
                )
                self._log_success(
                    attempt, prompt, system_prompt, parsed, p_tok, c_tok, cached,
                    (time.perf_counter() - start_t) * 1000,
                    "SUCCESS (HTTP 200 strict)" if strict else "SUCCESS (HTTP 200)", caller, cost_calc,
                )
                await self._on_success(attempt, response)
                return parsed
            except Exception as exc:
                if _is_json_schema_glitch(exc):
                    # Groq returns the rejected reply with the error; most are almost-JSON that a
                    # local repair turns into a valid object without another request.
                    salvaged = parse_structured_reply(failed_generation_text(exc), response_model)
                    if salvaged is not None:
                        cost_calc = cost_tracker.calculate_cost(attempt.model, 0, 0, is_free_tier=is_free_tier_model(attempt.model))
                        self._log_success(
                            attempt, prompt, system_prompt, salvaged, 0, 0, 0,
                            (time.perf_counter() - start_t) * 1000, "SUCCESS (repaired rejected reply)", caller, cost_calc,
                        )
                        await self._on_success(attempt, None)
                        return salvaged
                    logger.warning("[%s] %s schema reply rejected (strict=%s); retrying in json_object mode.", attempt.model, caller, strict)
                    try:
                        parsed, p_tok, c_tok, cached, cost_calc, response = await self._invoke_and_parse_structured(
                            attempt,
                            self._build_json_object_fallback_messages(messages, response_model),
                            response_model,
                            {"type": "json_object"},
                            temperature,
                            user_id,
                            session,
                        )
                        self._log_success(
                            attempt, prompt, system_prompt, parsed, p_tok, c_tok, cached,
                            (time.perf_counter() - start_t) * 1000, "SUCCESS (HTTP 200 json_object fallback)", caller, cost_calc,
                        )
                        await self._on_success(attempt, response)
                        return parsed
                    except Exception as fallback_exc:
                        exc = fallback_exc
                await self._on_failure(attempt, exc, prompt, system_prompt, (time.perf_counter() - start_t) * 1000, caller)
        return None

    def health_snapshot(self) -> Dict[str, Dict[str, Any]]:
        """Current cooldowns per model and key (key ids are hashed), for the admin panel and debugging."""
        return self.health.snapshot()


llm_service = LLMService()
