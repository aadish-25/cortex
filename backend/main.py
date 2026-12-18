from contextlib import asynccontextmanager
import logging
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.core.config import settings
from backend.core.logging_config import setup_logging
from backend.db.database import init_db

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    import asyncio
    from backend.core.logging_config import is_test_environment
    # Initialize enterprise rotating file logging into cortex/logs/general/
    setup_logging(mode="general")
    # Local rerank/embedding run many threads; Windows power throttling made them ~10x slower.
    from backend.core.process_priority import disable_power_throttling
    disable_power_throttling()
    # Initialize database tables on startup
    await init_db()
    # Ensure Qdrant user memories collection and payload indexes exist
    try:
        from backend.db.qdrant import get_qdrant_client, init_user_memories_collection
        from backend.services.retrieval.semantic_cache import init_query_cache_collection
        qdrant_client = get_qdrant_client()
        init_user_memories_collection(qdrant_client)
        init_query_cache_collection(qdrant_client)
    except Exception as exc:
        logger.warning("Qdrant user memories collection init skipped at startup: %s", exc)
    if not is_test_environment():
        from backend.services.vector.embedding_service import warmup_embedding_models
        from backend.services.retrieval.reranker_service import warmup_reranker

        def _warmup_local_models() -> None:
            warmup_embedding_models()
            warmup_reranker()

        try:
            from backend.db.redis import redis_manager
            from backend.core.rate_limiter import rate_limiter

            logger.info("Preloading local retrieval models and warming Redis connections...")
            await asyncio.gather(
                asyncio.to_thread(_warmup_local_models),
                redis_manager.get_client(),
                rate_limiter.warm_up(),
            )
            logger.info("Local retrieval, reranker models, and Redis pools warmed up and ready.")
        except Exception as exc:
            logger.warning("Startup warmup failed (will lazy-load on first query): %s", exc)

    # Token usage rows are queued and committed in batches by this process (flushed on shutdown)
    from backend.services.orchestration.cost_tracker import cost_tracker

    if not is_test_environment():
        cost_tracker.start_batch_writer()

    # The Jira outbox is drained only by Celery beat (drain_jira_outbox_task, every 60 s). A second
    # in-process drainer per API worker let two drainers pick up the same tickets.
    try:
        yield
    finally:
        await cost_tracker.stop_batch_writer()


docs_url = "/docs" if settings.ENVIRONMENT == "development" else None
redoc_url = "/redoc" if settings.ENVIRONMENT == "development" else None
openapi_url = "/openapi.json" if settings.ENVIRONMENT == "development" else None

app = FastAPI(
    title="Cortex API",
    description="Enterprise RAG Assistant Backend",
    version="0.1.0",
    docs_url=docs_url,
    redoc_url=redoc_url,
    openapi_url=openapi_url,
    lifespan=lifespan,
)

# CORS configuration for Vite React frontend
allowed_origins = [origin.strip() for origin in settings.FRONTEND_ORIGINS.split(",") if origin.strip()]

# In development/test environments, automatically permit local network origins (e.g. 192.168.x.x, 10.x.x.x, localhost)
dev_origin_regex = (
    r"^https?://(localhost|127\.0\.0\.1|192\.168\.\d+\.\d+|10\.\d+\.\d+\.\d+|172\.(1[6-9]|2\d|3[01])\.\d+\.\d+)(:\d+)?$"
    if settings.ENVIRONMENT.lower() in {"development", "dev", "test"}
    else None
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_origin_regex=dev_origin_regex,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Per-request SQL statement count, logged when the debug trace is on (development aid)
from backend.db.query_counter import QueryCounterMiddleware  # noqa: E402

app.add_middleware(QueryCounterMiddleware, log=settings.DEBUG_TRACE)

# Health check endpoint for zero-downtime deployment (DEPLOYMENT.md)
@app.get("/health", tags=["health"])
async def health_check():
    return {"status": "ok"}


# Register Routers
from backend.routers import actions, admin, auth, chat, connectors, documents, memories, users
app.include_router(auth.router)
app.include_router(users.router)
app.include_router(documents.router)
app.include_router(actions.router)
app.include_router(chat.router)
app.include_router(memories.router)
app.include_router(admin.router)
app.include_router(connectors.router)
