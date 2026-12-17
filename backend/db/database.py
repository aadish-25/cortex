from collections.abc import AsyncGenerator
import os
from pathlib import Path
import sys
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool
from sqlmodel import SQLModel

from backend.core.config import BASE_DIR, settings

# Ensure relative SQLite path resolves relative to project root
db_url = settings.DATABASE_URL
if db_url.startswith("sqlite+aiosqlite:///./"):
    sqlite_filename = db_url.replace("sqlite+aiosqlite:///./", "")
    resolved_path = (BASE_DIR / sqlite_filename).resolve().as_posix()
    db_url = f"sqlite+aiosqlite:///{resolved_path}"



def _needs_null_pool() -> bool:
    """
    Pooled asyncpg connections are bound to the event loop that opened them. Pytest and the
    Celery worker (one asyncio.run per task) start a new loop each time, so they must not reuse
    connections across loops. Set DB_NULLPOOL=1 to force it anywhere else.
    """
    if os.environ.get("DB_NULLPOOL", "").lower() in {"1", "true", "yes"}:
        return True
    if "pytest" in sys.modules:
        return True
    # `celery ...` runs a script named celery(.exe); `python -m celery ...` runs celery/__main__.py
    entry = Path(sys.argv[0] or "")
    return entry.stem.lower() == "celery" or entry.parent.name.lower() == "celery"


connect_args = {}
engine_kwargs = {
    "echo": False,
    "future": True,
}

if "sqlite" in db_url:
    connect_args["check_same_thread"] = False
    engine_kwargs["connect_args"] = connect_args
    engine_kwargs["pool_pre_ping"] = True
elif "postgresql" in db_url:
    if _needs_null_pool():
        engine_kwargs["poolclass"] = NullPool
    else:
        # The API runs one event loop for its whole life, so pooled connections are safe and save
        # a fresh Postgres connect on every request.
        engine_kwargs["pool_size"] = settings.DB_POOL_SIZE
        engine_kwargs["max_overflow"] = settings.DB_MAX_OVERFLOW
        engine_kwargs["pool_pre_ping"] = True
        engine_kwargs["pool_recycle"] = 1800

engine = create_async_engine(db_url, **engine_kwargs)

# Count statements and commits per request (see query_counter); a no-op outside a request.
from backend.db import query_counter  # noqa: E402

query_counter.install(engine.sync_engine)

# async_sessionmaker properly typed for AsyncSession (Item 3 in PROBLEMS_ENCOUNTERED.md)
async_session = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autocommit=False,
    autoflush=False,
)


def run_migrations() -> None:
    """Applies Alembic migrations up to head (synchronous; call from a worker thread)."""
    from alembic import command
    from alembic.config import Config

    cfg = Config(str(BASE_DIR / "alembic.ini"))
    cfg.set_main_option("script_location", str(BASE_DIR / "backend" / "migrations"))
    cfg.attributes["configure_logger"] = False
    command.upgrade(cfg, "head")


async def init_db() -> None:
    """
    Brings the database schema up to date.
    PostgreSQL: Alembic migrations (backend/migrations). New schema changes go in a new
    revision (`uv run alembic revision -m "..."`), never in this function.
    SQLite (local scratch only): create the tables directly.
    """
    import backend.models  # noqa: F401  register every table on SQLModel.metadata

    if "postgresql" in settings.DATABASE_URL:
        import asyncio

        # Alembic's env.py runs its own event loop, so it must not share this one
        await asyncio.to_thread(run_migrations)
        return

    import sqlalchemy as sa

    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)
        await conn.execute(sa.text(
            "CREATE UNIQUE INDEX IF NOT EXISTS uq_message_feedback_user ON message_feedback (message_id, user_id)"
        ))


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    async with async_session() as session:
        yield session
