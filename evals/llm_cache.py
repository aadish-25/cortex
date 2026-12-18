"""
On-disk SQLite LLM cache and free-tier enforcement wrapper for Cortex evals.

Keys every LLM response by SHA-256 of `(method, model_selector, system_prompt, prompt,
messages, response_schema_json)` so reruns are deterministic, resumable, and zero-cost,
while restricting live calls strictly to Groq and Gemini free tiers.
"""

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import os
import sqlite3
import time
from typing import Any, Dict, List, Optional, Tuple, Type

from pydantic import BaseModel

CACHE_DB_PATH = Path(__file__).resolve().parent / "cache" / "llm_cache.sqlite"


class EvalCallTracker:
    """Tracks per-query LLM invocations, cache hits/misses, and model IDs."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.total_calls: int = 0
        self.uncached_calls: int = 0
        self.cache_hits: int = 0
        self.models_used: List[str] = []

    def record(self, model_name: str, from_cache: bool) -> None:
        self.total_calls += 1
        if from_cache:
            self.cache_hits += 1
        else:
            self.uncached_calls += 1
        if model_name and model_name not in self.models_used:
            self.models_used.append(model_name)

    def snapshot(self) -> Dict[str, Any]:
        return {
            "total_calls": self.total_calls,
            "uncached_calls": self.uncached_calls,
            "cache_hits": self.cache_hits,
            "models_used": list(self.models_used),
        }


def _init_cache_db() -> sqlite3.Connection:
    CACHE_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(CACHE_DB_PATH))
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS llm_responses (
            cache_key TEXT PRIMARY KEY,
            method TEXT NOT NULL,
            model TEXT NOT NULL,
            response_text TEXT NOT NULL,
            created_at REAL NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def _make_cache_key(
    method: str,
    model_selector: str,
    prompt: str,
    system_prompt: Optional[str],
    messages: Optional[List[Dict[str, str]]],
    schema_json: str,
) -> str:
    payload = json.dumps(
        {
            "method": method,
            "model_selector": model_selector,
            "system_prompt": system_prompt or "",
            "prompt": prompt or "",
            "messages": messages or [],
            "schema": schema_json,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def install_cached_llm(
    preferred_provider: str = "groq",
    disable_openrouter: bool = True,
    strict_provider: bool = False,
) -> EvalCallTracker:
    """Monkeypatches `backend.services.orchestration.llm_service.llm_service` cleanly for evals."""
    from backend.core.config import settings
    from backend.services.orchestration.llm_service import KeyPool, llm_service

    tracker = EvalCallTracker()

    # Rebuild pools safely from current eval environment (OpenRouter cleared)
    llm_service.groq_pool = (KeyPool("Groq", settings.GROQ_EVAL_API_KEYS) if settings.GROQ_EVAL_API_KEYS else KeyPool("Groq", settings.GROQ_API_KEYS, settings.GROQ_API_KEY))
    if os.environ.get("EVAL_SPREAD_KEYS") == "1":  # round-robin: a used key goes to the back
        pool = llm_service.groq_pool

        async def _rotate_after_use(key):
            if key in pool.valid_keys:
                pool.valid_keys.remove(key)
                pool.valid_keys.append(key)

        pool.mark_success = _rotate_after_use
    llm_service.gemini_pool = KeyPool("Gemini", settings.GEMINI_API_KEYS, settings.GEMINI_API_KEY)
    if disable_openrouter:
        llm_service.openrouter_pool = KeyPool("OpenRouter", "", "")

    def _free_tier_cascade():
        if preferred_provider == "gemini":
            if strict_provider:
                return [("gemini", llm_service.gemini_pool, settings.GEMINI_MODELS)]
            return [
                ("gemini", llm_service.gemini_pool, settings.GEMINI_MODELS),
                ("groq", llm_service.groq_pool, settings.GROQ_MODELS),
            ]
        if strict_provider:
            return [("groq", llm_service.groq_pool, settings.GROQ_MODELS)]
        return [
            ("groq", llm_service.groq_pool, settings.GROQ_MODELS),
            ("gemini", llm_service.gemini_pool, settings.GEMINI_MODELS),
        ]

    llm_service._get_provider_cascade = _free_tier_cascade  # type: ignore[method-assign]

    orig_generate_text = llm_service.generate_text.__func__
    orig_generate_stream = llm_service.generate_stream.__func__
    orig_generate_structured = llm_service.generate_structured.__func__

    async def cached_generate_text(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.2,
        user_id: Optional[Any] = None,
        session: Optional[Any] = None,
        role: Optional[str] = None,
    ) -> str:
        sel = model or f"cascade:{preferred_provider}"
        key = _make_cache_key("generate_text", sel, prompt, system_prompt, None, "")
        conn = _init_cache_db()
        try:
            row = conn.execute("SELECT model, response_text FROM llm_responses WHERE cache_key = ?", (key,)).fetchone()
            if row is not None:
                tracker.record(row[0], from_cache=True)
                return row[1]
        finally:
            conn.close()

        import asyncio
        result = ""
        for attempt in range(3):
            try:
                result = await orig_generate_text(
                    self, prompt=prompt, system_prompt=system_prompt, model=model,
                    temperature=temperature, user_id=user_id, session=session,
                    **({"role": role} if role else {}),
                )
                break
            except Exception:
                if attempt == 2:
                    raise
                await asyncio.sleep(10 * (attempt + 1))

        used_model = model or settings.LLM_PIN_MODEL or (settings.GEMINI_MODELS[0] if preferred_provider == "gemini" else settings.GROQ_MODELS[0])
        if result:
            conn = _init_cache_db()
            try:
                conn.execute(
                    "INSERT OR REPLACE INTO llm_responses (cache_key, method, model, response_text, created_at) VALUES (?, ?, ?, ?, ?)",
                    (key, "generate_text", used_model, result, time.time()),
                )
                conn.commit()
            finally:
                conn.close()
        tracker.record(used_model, from_cache=False)
        return result

    async def cached_generate_stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        messages: Optional[List[Dict[str, str]]] = None,
        model: Optional[str] = None,
        temperature: float = 0.2,
        user_id: Optional[Any] = None,
        session: Optional[Any] = None,
        role: Optional[str] = None,
    ):
        sel = model or f"cascade:{preferred_provider}"
        key = _make_cache_key("generate_stream", sel, prompt, system_prompt, messages, "")
        conn = _init_cache_db()
        try:
            row = conn.execute("SELECT model, response_text FROM llm_responses WHERE cache_key = ?", (key,)).fetchone()
            if row is not None:
                tracker.record(row[0], from_cache=True)
                if row[1]:
                    yield row[1]
                return
        finally:
            conn.close()

        chunks: List[str] = []
        async for tok in orig_generate_stream(
            self, prompt=prompt, system_prompt=system_prompt, messages=messages,
            model=model, temperature=temperature, user_id=user_id, session=session, **({"role": role} if role else {}),
        ):
            chunks.append(tok)
            yield tok

        full = "".join(chunks)
        used_model = model or settings.LLM_PIN_MODEL or (settings.GEMINI_MODELS[0] if preferred_provider == "gemini" else settings.GROQ_MODELS[0])
        conn = _init_cache_db()
        try:
            conn.execute(
                "INSERT OR REPLACE INTO llm_responses (cache_key, method, model, response_text, created_at) VALUES (?, ?, ?, ?, ?)",
                (key, "generate_stream", used_model, full, time.time()),
            )
            conn.commit()
        finally:
            conn.close()
        tracker.record(used_model, from_cache=False)

    async def cached_generate_structured(
        self,
        prompt: str,
        response_model: Type[BaseModel],
        system_prompt: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.1,
        user_id: Optional[Any] = None,
        session: Optional[Any] = None,
        role: Optional[str] = None,
    ):
        sel = model or f"cascade:{preferred_provider}"
        schema_str = json.dumps(response_model.model_json_schema(), sort_keys=True)
        key = _make_cache_key("generate_structured", sel, prompt, system_prompt, None, schema_str)
        conn = _init_cache_db()
        try:
            row = conn.execute("SELECT model, response_text FROM llm_responses WHERE cache_key = ?", (key,)).fetchone()
            if row is not None:
                tracker.record(row[0], from_cache=True)
                if not row[1]:
                    return None
                return response_model.model_validate_json(row[1])
        finally:
            conn.close()

        import asyncio
        parsed = None
        for attempt in range(3):
            parsed = await orig_generate_structured(
                self, prompt=prompt, response_model=response_model, system_prompt=system_prompt,
                model=model, temperature=temperature, user_id=user_id, session=session, **({"role": role} if role else {}),
            )
            if parsed is not None or attempt == 2:
                break
            await asyncio.sleep(15 * (attempt + 1))
        used_model = model or settings.LLM_PIN_MODEL or (settings.GEMINI_MODELS[0] if preferred_provider == "gemini" else settings.GROQ_MODELS[0])
        if parsed is not None:
            conn = _init_cache_db()
            try:
                conn.execute(
                    "INSERT OR REPLACE INTO llm_responses (cache_key, method, model, response_text, created_at) VALUES (?, ?, ?, ?, ?)",
                    (key, "generate_structured", used_model, parsed.model_dump_json(), time.time()),
                )
                conn.commit()
            finally:
                conn.close()
        tracker.record(used_model, from_cache=False)
        return parsed

    import types
    llm_service.generate_text = types.MethodType(cached_generate_text, llm_service)  # type: ignore[method-assign]
    llm_service.generate_stream = types.MethodType(cached_generate_stream, llm_service)  # type: ignore[method-assign]
    llm_service.generate_structured = types.MethodType(cached_generate_structured, llm_service)  # type: ignore[method-assign]
    return tracker
