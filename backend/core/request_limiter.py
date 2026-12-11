"""Fixed-window request limits for login attempts and chat messages.

Uses Redis SET NX EX + INCR in one transaction so limits hold across workers, with an in-process fallback
when Redis is down. Separate from core/rate_limiter.py, which paces outbound LLM calls.
"""
import logging
import time
from typing import Dict, Tuple

from fastapi import HTTPException, Request, status

from backend.core.config import settings
from backend.core.logging_config import is_test_environment
from backend.db.redis import redis_manager

logger = logging.getLogger(__name__)

_memory_windows: Dict[str, Tuple[float, int]] = {}


async def _hit(key: str, limit: int, window_s: int) -> int:
    """Counts one request in the current window and returns the count so far."""
    client = await redis_manager.get_client()
    if client is not None:
        try:
            redis_key = f"cortex:reqlimit:{key}"
            # One MULTI/EXEC: create the key with its TTL if missing, then count. A crash between a
            # separate INCR and EXPIRE could leave a counter with no TTL that blocks forever.
            pipe = client.pipeline(transaction=True)
            pipe.set(redis_key, 0, ex=window_s, nx=True)
            pipe.incr(redis_key)
            _, count = await pipe.execute()
            return int(count)
        except Exception as exc:
            logger.warning("Request limiter Redis error (%s); using in-process counter", exc)
    now = time.time()
    started, count = _memory_windows.get(key, (now, 0))
    if now - started >= window_s:
        started, count = now, 0
    count += 1
    _memory_windows[key] = (started, count)
    return count


async def enforce_limit(key: str, limit: int, window_s: int, what: str) -> None:
    if is_test_environment() and not settings.ENFORCE_REQUEST_LIMITS_IN_TESTS:
        return
    if await _hit(key, limit, window_s) > limit:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Too many {what}. Please wait a moment and try again.",
            headers={"Retry-After": str(window_s)},
        )


def client_ip(request: Request) -> str:
    return request.client.host if request.client else "unknown"


async def enforce_login_limit(request: Request, identifier: str) -> None:
    account = (identifier or '').strip().lower()[:128]
    key = f"login:{client_ip(request)}:{account}"
    await enforce_limit(key, settings.LOGIN_RATE_LIMIT_ATTEMPTS, settings.LOGIN_RATE_LIMIT_WINDOW_S, "login attempts")
    # Also cap one account across all IPs, so guessing from many addresses still hits a limit.
    await enforce_limit(
        f"login-account:{account}",
        settings.LOGIN_RATE_LIMIT_PER_ACCOUNT,
        settings.LOGIN_RATE_LIMIT_WINDOW_S,
        "login attempts",
    )


async def enforce_upload_limit(user_id: str) -> None:
    key = f"upload:{user_id}"
    await enforce_limit(key, settings.UPLOAD_RATE_LIMIT, settings.UPLOAD_RATE_LIMIT_WINDOW_S, "uploads")


async def enforce_chat_limit(user_id: str) -> None:
    key = f"chat:{user_id}"
    await enforce_limit(key, settings.CHAT_RATE_LIMIT_MESSAGES, settings.CHAT_RATE_LIMIT_WINDOW_S, "messages")
