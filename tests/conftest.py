import asyncio
from collections.abc import AsyncGenerator
import os
import sys

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncSession

# Ensure project root is in sys.path for pytest (Problem 2 in PROBLEMS_ENCOUNTERED.md)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.core.config import settings


def _use_separate_test_database() -> None:
    """
    Points the test run at its own database so tests never write to the dev database.
    TEST_DATABASE_URL wins; otherwise a Postgres DATABASE_URL gets a `_test` suffix on its
    database name, and that database is created if missing. Set CORTEX_TESTS_USE_DEV_DB=1 to opt out.
    """
    if os.getenv("CORTEX_TESTS_USE_DEV_DB", "").lower() in {"1", "true", "yes"}:
        return
    from sqlalchemy.engine import make_url

    test_url = os.getenv("TEST_DATABASE_URL")
    if not test_url:
        base = make_url(settings.DATABASE_URL)
        if not base.drivername.startswith("postgresql") or not base.database:
            return
        test_url = base.set(database=f"{base.database}_test").render_as_string(hide_password=False)
    # Under pytest-xdist each worker gets its own database, so parallel workers never share rows.
    worker = os.getenv("PYTEST_XDIST_WORKER")
    if worker:
        worker_url = make_url(test_url)
        test_url = worker_url.set(database=f"{worker_url.database}_{worker}").render_as_string(hide_password=False)
    settings.DATABASE_URL = test_url
    os.environ["DATABASE_URL"] = test_url

    url = make_url(test_url)
    if not url.drivername.startswith("postgresql"):
        return

    import asyncpg

    async def _ensure_exists() -> None:
        conn = await asyncpg.connect(
            user=url.username, password=url.password, host=url.host or "localhost",
            port=url.port or 5432, database="postgres",
        )
        try:
            exists = await conn.fetchval("SELECT 1 FROM pg_database WHERE datname = $1", url.database)
            if not exists:
                await conn.execute(f'CREATE DATABASE "{url.database}"')
        finally:
            await conn.close()

    asyncio.run(_ensure_exists())


_use_separate_test_database()

from backend.core.logging_config import setup_logging  # noqa: E402
from backend.db.database import async_session, init_db  # noqa: E402

# Initialize structured test logging into cortex/logs/test/
setup_logging(mode="test")


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--run-llm",
        action="store_true",
        default=False,
        help="Run tests marked @pytest.mark.llm that invoke live external LLM providers.",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    run_llm = config.getoption("--run-llm") or os.getenv("CORTEX_RUN_LLM_TESTS", "").lower() in {"1", "true", "yes"}
    if run_llm:
        return
    skip_llm = pytest.mark.skip(reason="Skipped live-LLM test by default (pass --run-llm or set CORTEX_RUN_LLM_TESTS=1)")
    for item in items:
        if "llm" in item.keywords:
            item.add_marker(skip_llm)


@pytest.fixture(scope="session", autouse=True)
def setup_database():
    """Migrate the test database once per session and seed the demo accounts the tests log in as."""
    asyncio.run(init_db())
    db_name = settings.DATABASE_URL.rstrip("/").rsplit("/", 1)[-1].split("?", 1)[0]
    worker = os.getenv("PYTEST_XDIST_WORKER", "")
    if worker and db_name.endswith(f"_{worker}"):
        db_name = db_name[: -len(worker) - 1]
    if db_name.endswith("_test") or os.getenv("TEST_DATABASE_URL"):
        from scripts.seed_users import seed_users

        # Fixture password the auth tests expect; only ever applied to the test database
        settings.CORTEX_BOOTSTRAP_ADMIN_PASSWORD = os.getenv("TEST_ADMIN_PASSWORD", "admin123")
        asyncio.run(seed_users())


@pytest.fixture
def async_session_factory():
    """Provides the shared SQLAlchemy async_sessionmaker factory for unit tests."""
    return async_session


@pytest_asyncio.fixture
async def db_session() -> AsyncGenerator[AsyncSession, None]:
    """Provide an isolated database session per test."""
    async with async_session() as session:
        yield session
