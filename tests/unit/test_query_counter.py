"""The per-request SQL statement counter (step 0 of the DB query audit)."""
import asyncio

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from backend.db import query_counter


@pytest.mark.asyncio
async def test_counts_statements_and_commits_in_the_current_context():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    query_counter.install(engine.sync_engine)
    query_counter.install(engine.sync_engine)  # installing twice must not double count
    try:
        counter = query_counter.start_counting()
        async with engine.begin() as conn:
            await conn.execute(text("SELECT 1"))
            await conn.execute(text("SELECT 2"))
        assert counter.statements == 2
        assert counter.commits == 1
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_tasks_started_by_a_request_add_to_its_counter():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    query_counter.install(engine.sync_engine)
    try:
        counter = query_counter.start_counting()

        async def side_task():
            async with engine.connect() as conn:
                await conn.execute(text("SELECT 1"))

        await asyncio.create_task(side_task())
        assert counter.statements == 1
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_middleware_gives_each_request_its_own_counter():
    seen = []

    async def app(scope, receive, send):
        seen.append(query_counter.current_count())

    middleware = query_counter.QueryCounterMiddleware(app, log=False)
    await middleware({"type": "http", "method": "GET", "path": "/a"}, None, None)
    await middleware({"type": "http", "method": "GET", "path": "/b"}, None, None)
    assert seen[0] is not None and seen[1] is not None
    assert seen[0] is not seen[1]
