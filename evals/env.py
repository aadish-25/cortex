"""
Strict environment isolation for Cortex evaluation runs.

MUST be called BEFORE importing any `backend.*` module so `settings = Settings()` and
SQLAlchemy's module-level `engine` bind strictly to the `cortex_eval` database and Qdrant
evaluation collection (`cortex_eval`, `cortex_eval_baseline`, or `cortex_eval_poison`).
"""

import os
from pathlib import Path
import re
import sys
from typing import Optional
from urllib.parse import urlparse, urlunparse

from dotenv import dotenv_values

MAIN_REPO_ROOT = Path(__file__).resolve().parent.parent
ALLOWED_EVAL_COLLECTIONS = {
    "cortex_eval",
    "cortex_eval_baseline",
    "cortex_eval_poison",
    "cortex_eval_36",
    "cortex_eval_81",
    "cortex_eval_126",
    "cortex_eval_baseline_36",
    "cortex_eval_baseline_81",
    "cortex_eval_baseline_126",
    "cortex_eval_baseline_poison",
    "cortex_eval_sec180",
}
EVAL_DB_NAME = "cortex_eval"


def _rewrite_db_url_to_eval(raw_url: str, target_db: str = EVAL_DB_NAME) -> str:
    parsed = urlparse(raw_url)
    return urlunparse(parsed._replace(path=f"/{target_db}"))


def setup_eval_environment(
    repo_root: Optional[Path] = None,
    collection_name: str = "cortex_eval",
    db_name: str = EVAL_DB_NAME,
) -> Path:
    """Configures isolated DB, Qdrant collection, and free-tier-only API env vars before backend imports."""
    if collection_name not in ALLOWED_EVAL_COLLECTIONS:
        raise ValueError(f"Unsafe Qdrant eval collection {collection_name!r}; allowed={ALLOWED_EVAL_COLLECTIONS}")
    if db_name == "cortex_db":
        raise ValueError("Refusing to point eval harness at production cortex_db!")

    target_root = Path(repo_root).resolve() if repo_root else MAIN_REPO_ROOT
    env_file = MAIN_REPO_ROOT / ".env"
    if env_file.exists():
        for k, v in dotenv_values(env_file).items():
            if v is not None and k not in os.environ:
                os.environ[k] = v

    raw_db_url = os.environ.get("DATABASE_URL", "")
    if not raw_db_url:
        raise RuntimeError("DATABASE_URL missing from environment and .env")

    os.environ["DATABASE_URL"] = _rewrite_db_url_to_eval(raw_db_url, target_db=db_name)
    os.environ["QDRANT_COLLECTION"] = collection_name

    # Hard rule: free-tier Groq and Gemini ONLY (block OpenRouter / paid APIs)
    for blocked_var in (
        "OPENROUTER_API_KEYS",
        "OPENROUTER_API_KEY",
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "META_API_KEY",
    ):
        os.environ[blocked_var] = ""

    # Ensure target checkout resolves first for `backend.*`, while keeping MAIN_REPO_ROOT for `evals.*`
    main_str = str(MAIN_REPO_ROOT)
    target_str = str(target_root)
    if main_str not in sys.path:
        sys.path.append(main_str)
    if target_str in sys.path:
        sys.path.remove(target_str)
    sys.path.insert(0, target_str)

    # Guard against accidental pre-import of backend.core.config
    if "backend.core.config" in sys.modules:
        from backend.core.config import settings
        if settings.QDRANT_COLLECTION != collection_name:
            raise RuntimeError(
                f"backend.core.config imported before setup_eval_environment! "
                f"Expected QDRANT_COLLECTION={collection_name!r}, got {settings.QDRANT_COLLECTION!r}"
            )
    else:
        from backend.core.config import settings
        assert settings.QDRANT_COLLECTION == collection_name
        assert urlparse(settings.DATABASE_URL).path.lstrip("/") == db_name

    return target_root


async def ensure_eval_database_exists(db_name: str = EVAL_DB_NAME) -> None:
    """Creates the isolated PostgreSQL evaluation database if missing (never touches cortex_db data)."""
    import asyncpg

    raw_url = os.environ["DATABASE_URL"]
    maint_url = re.sub(r"\+asyncpg", "", _rewrite_db_url_to_eval(raw_url, target_db="postgres"))
    conn = await asyncpg.connect(maint_url)
    try:
        exists = await conn.fetchval("SELECT 1 FROM pg_database WHERE datname = $1", db_name)
        if not exists:
            safe_name = re.sub(r"[^a-zA-Z0-9_]", "", db_name)
            await conn.execute(f'CREATE DATABASE "{safe_name}"')
    finally:
        await conn.close()
