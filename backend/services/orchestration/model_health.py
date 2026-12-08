"""Per-model health and rate-limit state for the LLM gateway.

Groq enforces limits per model and per organization, so one busy model must not block the others.
Each (model, key) pair gets its own cooldown, taken from the provider's rate-limit headers when it
sends them. Provider-side failures (timeouts, 5xx, a model that no longer exists) open a breaker for
the whole model. When a cooldown runs out the model is tried again on the next call, so traffic
moves back to the primary model on its own once it recovers.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import logging
import re
import time
from typing import Any, Dict, Iterable, List, Mapping, Optional

logger = logging.getLogger(__name__)

# Stop sending to a key once fewer tokens than this remain in its per-minute window.
LOW_TOKEN_WATERMARK = 1200
DEFAULT_RATE_LIMIT_COOLDOWN_S = 20.0
DAILY_LIMIT_COOLDOWN_S = 3600.0
MODEL_GONE_COOLDOWN_S = 3600.0
BREAKER_BASE_S = 10.0
BREAKER_MAX_S = 300.0

_DURATION_PART = re.compile(r"(\d+(?:\.\d+)?)(ms|h|m|s)")


def parse_reset_duration(value: Optional[str]) -> Optional[float]:
    """Parses Groq/OpenAI reset values such as '7.66s', '2m59.56s', '120ms' or '12' into seconds."""
    if value is None:
        return None
    text = str(value).strip().lower()
    if not text:
        return None
    try:
        return max(0.0, float(text))
    except ValueError:
        pass
    total = 0.0
    matched = False
    for amount, unit in _DURATION_PART.findall(text):
        matched = True
        n = float(amount)
        total += n / 1000.0 if unit == "ms" else n * {"h": 3600.0, "m": 60.0, "s": 1.0}[unit]
    return total if matched else None


def normalize_headers(raw: Any) -> Dict[str, str]:
    """Lower-cases header names and strips LiteLLM's 'llm_provider-' prefix."""
    if not raw:
        return {}
    try:
        items = raw.items()
    except AttributeError:
        return {}
    out: Dict[str, str] = {}
    for key, val in items:
        name = str(key).lower()
        if name.startswith("llm_provider-"):
            name = name[len("llm_provider-"):]
        out[name] = str(val)
    return out


def headers_from_response(response: Any) -> Dict[str, str]:
    hidden = getattr(response, "_hidden_params", None) or {}
    return normalize_headers(hidden.get("additional_headers") if isinstance(hidden, dict) else None)


def headers_from_exception(exc: BaseException) -> Dict[str, str]:
    for candidate in (
        getattr(exc, "headers", None),
        getattr(exc, "litellm_response_headers", None),
        getattr(getattr(exc, "response", None), "headers", None),
    ):
        found = normalize_headers(candidate)
        if found:
            return found
    return {}


def classify_failure(exc: BaseException) -> str:
    """One of: rate_limit, timeout, server, model_gone, auth, schema, other."""
    name = type(exc).__name__.lower()
    text = str(exc).lower()
    if "ratelimit" in name or "429" in text or "rate limit" in text or "rate_limit" in text:
        return "rate_limit"
    if "json_validate_failed" in text or "failed to generate json" in text or "does not match the expected schema" in text:
        return "schema"
    if "timeout" in name or "timed out" in text:
        return "timeout"
    if "notfound" in name or "model_not_found" in text or "is unavailable for free" in text or "decommissioned" in text:
        return "model_gone"
    if any(code in text for code in ("401", "403", "unauthorized", "invalid_api_key")):
        return "auth"
    if any(tag in name for tag in ("serviceunavailable", "internalserver", "apiconnection", "badgateway")) or any(
        code in text for code in (" 500", " 502", " 503", " 504", "overloaded")
    ):
        return "server"
    return "other"


def _key_id(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]


@dataclass
class _State:
    until: float = 0.0
    failures: int = 0
    reason: str = ""


class ModelHealthRegistry:
    """Tracks when each model, and each key on each model, may be called again."""

    def __init__(self) -> None:
        self._keys: Dict[tuple[str, str], _State] = {}
        self._models: Dict[str, _State] = {}

    # ---- queries -------------------------------------------------------------------------------
    def model_wait(self, model: str) -> float:
        state = self._models.get(model)
        return max(0.0, state.until - time.monotonic()) if state else 0.0

    def key_wait(self, model: str, key: str) -> float:
        state = self._keys.get((model, _key_id(key)))
        key_left = max(0.0, state.until - time.monotonic()) if state else 0.0
        return max(key_left, self.model_wait(model))

    def ready_keys(self, model: str, keys: Iterable[str]) -> List[str]:
        return [k for k in keys if self.key_wait(model, k) <= 0.0]

    def soonest_wait(self, model: str, keys: Iterable[str]) -> float:
        waits = [self.key_wait(model, k) for k in keys]
        return min(waits) if waits else self.model_wait(model)

    def snapshot(self) -> Dict[str, Dict[str, Any]]:
        now = time.monotonic()
        out: Dict[str, Dict[str, Any]] = {}
        for model, state in self._models.items():
            out.setdefault(model, {})["model"] = {"cooldown_s": round(max(0.0, state.until - now), 1), "reason": state.reason}
        for (model, kid), state in self._keys.items():
            out.setdefault(model, {})[f"key:{kid}"] = {"cooldown_s": round(max(0.0, state.until - now), 1), "reason": state.reason}
        return out

    # ---- updates -------------------------------------------------------------------------------
    def _cool_key(self, model: str, key: str, seconds: float, reason: str) -> None:
        state = self._keys.setdefault((model, _key_id(key)), _State())
        state.until = max(state.until, time.monotonic() + max(0.5, seconds))
        state.reason = reason
        logger.info("[ModelHealth] %s key %s cooling %.1fs (%s)", model, _key_id(key), seconds, reason)

    def _open_model(self, model: str, seconds: float, reason: str) -> None:
        state = self._models.setdefault(model, _State())
        state.failures += 1
        state.until = time.monotonic() + seconds
        state.reason = reason
        logger.warning("[ModelHealth] %s unavailable for %.0fs (%s)", model, seconds, reason)

    def record_success(self, model: str, key: str, headers: Optional[Mapping[str, str]] = None) -> None:
        self._models.pop(model, None)
        state = self._keys.get((model, _key_id(key)))
        if state:
            state.failures = 0
        h = dict(headers or {})
        remaining_tokens = h.get("x-ratelimit-remaining-tokens")
        remaining_requests = h.get("x-ratelimit-remaining-requests")
        try:
            if remaining_requests is not None and int(float(remaining_requests)) <= 0:
                wait = parse_reset_duration(h.get("x-ratelimit-reset-requests")) or DAILY_LIMIT_COOLDOWN_S
                self._cool_key(model, key, min(wait, DAILY_LIMIT_COOLDOWN_S), "daily requests used up")
                return
            if remaining_tokens is not None and int(float(remaining_tokens)) < LOW_TOKEN_WATERMARK:
                wait = parse_reset_duration(h.get("x-ratelimit-reset-tokens")) or 10.0
                self._cool_key(model, key, min(wait, 60.0), f"{remaining_tokens} tokens left this minute")
        except ValueError:
            pass

    def record_failure(self, model: str, key: str, exc: BaseException, kind: Optional[str] = None) -> str:
        """Updates state for a failed call and returns the failure kind."""
        kind = kind or classify_failure(exc)
        if kind == "rate_limit":
            h = headers_from_exception(exc)
            text = str(exc).lower()
            if "per day" in text or "tokens per day" in text or "requests per day" in text:
                wait = parse_reset_duration(h.get("x-ratelimit-reset-requests")) or DAILY_LIMIT_COOLDOWN_S
                self._cool_key(model, key, min(max(wait, 60.0), DAILY_LIMIT_COOLDOWN_S), "daily limit")
            else:
                wait = (
                    parse_reset_duration(h.get("retry-after"))
                    or parse_reset_duration(h.get("x-ratelimit-reset-tokens"))
                    or DEFAULT_RATE_LIMIT_COOLDOWN_S
                )
                self._cool_key(model, key, min(wait, 120.0), "rate limited")
        elif kind in ("timeout", "server"):
            failures = self._models.get(model, _State()).failures
            self._open_model(model, min(BREAKER_MAX_S, BREAKER_BASE_S * (2 ** failures)), kind)
        elif kind == "model_gone":
            self._open_model(model, MODEL_GONE_COOLDOWN_S, "model unavailable")
        return kind


model_health = ModelHealthRegistry()
