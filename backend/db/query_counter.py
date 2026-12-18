"""Per-request SQL statement counter.

An SQLAlchemy engine event counts every statement and commit sent to the database. The counts go
into a mutable object held in a ContextVar, so tasks a request starts (the chat turn's memory and
quality sessions, the stream itself) add to the same counter as the request that started them.

QueryCounterMiddleware gives each HTTP request its own counter and, when DEBUG_TRACE is on, logs
the totals when the request ends. A chat turn also writes its count into the turn trace.
"""
from contextvars import ContextVar
from dataclasses import dataclass
import logging
import time
from typing import Any, Optional

from sqlalchemy import event
from sqlalchemy.engine import Engine

logger = logging.getLogger(__name__)


@dataclass
class QueryCount:
    statements: int = 0
    commits: int = 0

    def snapshot(self) -> "QueryCount":
        return QueryCount(self.statements, self.commits)


_current: ContextVar[Optional[QueryCount]] = ContextVar("db_query_count", default=None)


def start_counting() -> QueryCount:
    """Gives the current context (and tasks started from it from now on) a fresh counter."""
    counter = QueryCount()
    _current.set(counter)
    return counter


def current_count() -> Optional[QueryCount]:
    return _current.get()


def _on_execute(*_args: Any, **_kwargs: Any) -> None:
    counter = _current.get()
    if counter is not None:
        counter.statements += 1


def _on_commit(*_args: Any, **_kwargs: Any) -> None:
    counter = _current.get()
    if counter is not None:
        counter.commits += 1


def install(engine: Engine) -> None:
    """Attaches the listeners to a (sync) engine once. Async engines pass `engine.sync_engine`."""
    if not event.contains(engine, "before_cursor_execute", _on_execute):
        event.listen(engine, "before_cursor_execute", _on_execute)
    if not event.contains(engine, "commit", _on_commit):
        event.listen(engine, "commit", _on_commit)


class QueryCounterMiddleware:
    """Pure ASGI middleware: one counter per HTTP request, logged at the end when enabled."""

    def __init__(self, app: Any, *, log: bool = True) -> None:
        self.app = app
        self.log = log

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        counter = start_counting()
        t0 = time.perf_counter()
        try:
            await self.app(scope, receive, send)
        finally:
            if self.log and (counter.statements or counter.commits):
                logger.info(
                    "[DBQueries] %s %s statements=%d commits=%d ms=%.0f",
                    scope.get("method", ""),
                    scope.get("path", ""),
                    counter.statements,
                    counter.commits,
                    (time.perf_counter() - t0) * 1000.0,
                )
