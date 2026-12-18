from pathlib import Path
from typing import Optional
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent.parent
ENV_FILE = BASE_DIR / ".env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ENV_FILE if ENV_FILE.exists() else ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Environment-specific variables (Loaded strictly from .env)
    ENVIRONMENT: str = "development"
    FRONTEND_ORIGINS: str = "http://localhost:5173,http://127.0.0.1:5173"
    DATABASE_URL: str
    DB_POOL_SIZE: int = 10
    DB_MAX_OVERFLOW: int = 10
    REDIS_URL: str
    QDRANT_URL: str
    QDRANT_API_KEY: str = ""
    JWT_SECRET_KEY: str
    JWT_ALGORITHM: str
    CORTEX_BOOTSTRAP_ADMIN_PASSWORD: str = ""
    # Provider Multi-Key Rotation Pools (Priority: Groq -> Gemini -> OpenRouter free)
    GROQ_API_KEYS: str = ""
    # Separate Groq keys for eval scripts only; evals fall back to GROQ_API_KEYS when empty.
    GROQ_EVAL_API_KEYS: str = ""
    OPENROUTER_API_KEYS: str = ""
    GEMINI_API_KEYS: str = ""

    GROQ_API_KEY: str = ""
    OPENROUTER_API_KEY: str = ""
    GEMINI_API_KEY: str = ""
    ANTHROPIC_API_KEY: str = ""
    OPENAI_API_KEY: str = ""
    META_API_KEY: str = ""

    # Jira Service Management (JSM) & Atlassian Cloud Integration
    JIRA_BASE_URL: str = ""
    JIRA_API_EMAIL: str = ""
    JIRA_API_TOKEN: str = ""
    JIRA_DEFAULT_PROJECT_KEY: str = "ITSD"

    # Web search: providers are tried in this order, skipping any without a key; DuckDuckGo's HTML
    # page needs no key and is the last resort.
    SERPAPI_API_KEY: str = ""
    TAVILY_API_KEY: str = ""
    WEB_SEARCH_MAX_RESULTS: int = 6
    WEB_SEARCH_TIMEOUT_S: float = 8.0

    # External MCP Integrations (Phase 6)
    GITHUB_API_TOKEN: str = ""
    GITHUB_DEFAULT_REPO: str = ""
    # GitHub is reached through GitHub's hosted MCP server in read-only mode. Use a fine-grained
    # token with read-only access to the one repository. Cortex only calls the tools listed below.
    GITHUB_MCP_URL: str = "https://api.githubcopilot.com/mcp/readonly"
    GITHUB_MCP_TOOLSETS: str = "repos,issues,pull_requests,actions"
    GITHUB_MCP_ALLOWED_TOOLS: list[str] = [
        "get_file_contents", "search_code", "list_commits", "get_commit", "list_branches",
        "list_issues", "issue_read", "search_issues",
        "list_pull_requests", "pull_request_read", "search_pull_requests",
        "actions_list", "actions_get",
    ]
    # Tool calls one connector part may make in its loop (the model picks each next call).
    CONNECTOR_MAX_TOOL_STEPS: int = 3
    # Optional Fernet key for connector tokens saved from the Connectors page. Empty = Cortex makes
    # and keeps its own key (see backend/core/secret_box.py).
    CONNECTOR_SECRETS_KEY: str = ""
    GOOGLE_DRIVE_API_KEY: str = ""
    GOOGLE_DRIVE_ROOT_FOLDER_ID: str = ""

    # Cloudinary Cloud Storage Integration
    ENABLE_CLOUDINARY_STORAGE: bool = False
    CLOUDINARY_CLOUD_NAME: str = ""
    CLOUDINARY_API_KEY: str = ""
    CLOUDINARY_API_SECRET: str = ""
    CLOUDINARY_URL: str = ""
    CLOUDINARY_ROOT_FOLDER: str = "cortex"

    # Provider Default Models
    GROQ_DEFAULT_MODEL: str = "groq/qwen/qwen3.8-27b"
    OPENROUTER_DEFAULT_MODEL: str = "openrouter/nvidia/nemotron-3.5-lightning:free"
    GEMINI_DEFAULT_MODEL: str = "gemini/gemini-3-flash-preview"

    # Multi-Model Cascade Lists per Provider
    GROQ_MODELS: list[str] = [
        "groq/qwen/qwen3.8-27b",
        "groq/openai/gpt-oss-120b",
        "groq/openai/gpt-oss-20b",
    ]
    OPENROUTER_FREE_MODELS: list[str] = [
        "openrouter/nvidia/nemotron-3.5-lightning:free",
        "openrouter/particle-ai/particle-1:free",
        "openrouter/inclusionai/ling-3.2-flash:free",
    ]
    GEMINI_MODELS: list[str] = [
        "gemini/gemini-3-flash-preview",
        "gemini/gemini-flash-latest",
    ]

    # LLM Gateway & Active Provider Configuration
    DEFAULT_LLM_PROVIDER: str = "groq"
    DEFAULT_LLM_MODEL: str = "groq/qwen/qwen3.8-27b"
    FAST_ROUTING_MODEL: str = "groq/qwen/qwen3.8-27b"
    SYNTHESIS_MODEL: str = "groq/qwen/qwen3.8-27b"

    # Billing tier per provider. OpenRouter is decided per model (":free" suffix = no charge).
    # Set to False when a paid key is configured so usage is recorded as real spend.
    GROQ_FREE_TIER: bool = True
    GEMINI_FREE_TIER: bool = True

    # Provider failover. When a provider is cooling down after a 429, wait at most this long
    # before moving to the next provider. Evals set LLM_FAILOVER_ON_RATE_LIMIT=false to keep
    # every call on the same model.
    LLM_FAILOVER_ON_RATE_LIMIT: bool = True
    # Evals pin every LLM call to one model (no role routing, no failover) so runs are comparable.
    # Empty in normal use. LLM_PIN_MAX_WAITS bounds how many cooldowns a pinned call waits out.
    LLM_PIN_MODEL: str = ""
    LLM_PIN_MAX_WAITS: int = 20
    LLM_RATE_LIMIT_MAX_WAIT_S: float = 1.5

    # Model per call role. Groq rate limits are per model, so each role gets its own budget:
    # helpers (titles, summaries, CRAG rewrites, memory, feasibility) never slow the planner or
    # the answer. Each list is tried in order before the rest of the cascade.
    # Evals set LLM_ROLE_ROUTING=false to keep the plain cascade order.
    LLM_ROLE_ROUTING: bool = True
    # The "planner" role is the router call (services/orchestration/router.py).
    PLANNER_MODELS: list[str] = ["groq/qwen/qwen3.8-27b", "groq/openai/gpt-oss-120b"]
    HELPER_MODELS: list[str] = ["groq/qwen/qwen3.8-27b", "groq/openai/gpt-oss-20b"]
    SYNTHESIS_MODELS: list[str] = ["groq/qwen/qwen3.8-27b", "groq/openai/gpt-oss-120b"]
    # Groq models whose strict json_schema mode is enforced while decoding, so replies always fit
    # the schema. qwen3.8-27b accepts strict=true but still returned "Failed to generate JSON" in a
    # live check on 2026-12-08, so it is not listed. Qwen stays first for every role; gpt-oss is
    # the fallback when Qwen is rate-limited or failing.
    LLM_STRICT_SCHEMA_MODELS: list[str] = [
        "groq/openai/gpt-oss-120b",
        "groq/openai/gpt-oss-20b",
    ]
    LLM_REASONING_EFFORT: str = "low"  # gpt-oss only; keeps routing calls fast
    LLM_STRUCTURED_TIMEOUT_S: float = 12.0
    LLM_TEXT_TIMEOUT_S: float = 15.0
    LLM_STREAM_TIMEOUT_S: float = 30.0
    LLM_STREAM_FIRST_TOKEN_TIMEOUT_S: float = 8.0
    # When every model is cooling down, wait at most this long for the first one to recover.
    LLM_MAX_COOLDOWN_WAIT_S: float = 6.0

    # LLM call log (logs/general/llm_calls.log). Off by default: prompts carry confidential
    # document text and personal data. Metadata (model, tokens, latency, cost) is always logged.
    LOG_LLM_PROMPTS: bool = False
    LLM_LOG_MAX_BYTES: int = 5_000_000
    LLM_LOG_BACKUP_COUNT: int = 3

    # Account and abuse limits
    # Onboarding password for new accounts, set only in .env (never in code or git): every API except
    # change-password, /auth/me and logout refuses a user still on it. Optional so processes that
    # never create accounts (Celery worker, beat) start without it; creating or approving a user
    # fails with a clear error when it is missing.
    DEFAULT_ORGANIZATION_PASSWORD: Optional[str] = Field(default=None, min_length=8)
    # Comma-separated earlier defaults (e.g. one that leaked). Accounts still on one of them are
    # forced to change too, and nobody can pick one as a new password.
    RETIRED_DEFAULT_PASSWORDS: str = ""
    LOGIN_RATE_LIMIT_ATTEMPTS: int = 10       # per client IP + identifier
    LOGIN_RATE_LIMIT_WINDOW_S: int = 300
    LOGIN_RATE_LIMIT_PER_ACCOUNT: int = 30    # per identifier, across all IPs
    UPLOAD_RATE_LIMIT: int = 20               # attachment uploads per user
    UPLOAD_RATE_LIMIT_WINDOW_S: int = 60
    CHAT_RATE_LIMIT_MESSAGES: int = 30        # per user
    CHAT_RATE_LIMIT_WINDOW_S: int = 60
    MAX_CHAT_MESSAGE_CHARS: int = 8000
    # Longer messages get a short "please shorten" reply and no model call.
    MAX_PROMPT_WORDS: int = 500
    # Development aid: send a per-turn debug trace (route, scores, CRAG, errors) to the chat UI.
    # Turn this off before deploying.
    DEBUG_TRACE: bool = True
    ENFORCE_REQUEST_LIMITS_IN_TESTS: bool = False

    # Internal pipeline constants
    QDRANT_COLLECTION: str = "cortex_documents"
    QDRANT_USER_MEMORIES_COLLECTION: str = "cortex_user_memories"
    QDRANT_QUERY_CACHE_COLLECTION: str = "cortex_query_cache"
    MAX_CONVERSATION_TOKENS: int = 8000
    EMBEDDING_MODEL: str = "BAAI/bge-small-en-v1.5"
    RERANKER_MODEL: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 1440
    RERANKER_CONFIDENCE_THRESHOLD: float = 0.75
    CRAG_RECOVERY_THRESHOLD: float = 0.50
    RERANKER_FUZZY_THRESHOLD: float = 0.25
    RETRIEVAL_ALPHA: float = 0.5
    RRF_K: int = 60
    DENSE_TOP_K: int = 25
    SPARSE_TOP_K: int = 25
    RRF_TOP_K: int = 25
    FINAL_TOP_K: int = 5

    # Chunking. Changing these needs a re-index. The embedder and the reranker
    # read 512 tokens, so keep CHUNK_SIZE_CHARS + header well under ~1,800 chars.
    CHUNK_SIZE_CHARS: int = 1000
    CHUNK_OVERLAP_CHARS: int = 150

    # Semantic retrieval cache: a near-identical standalone query (cosine >= threshold)
    # from the same access group reuses the earlier chunk ids. Chunks are re-fetched
    # with the user's RBAC filter and re-ranked; only a HIGH result is served.
    # Answers are never cached. Any document change clears the cache.
    SEMANTIC_CACHE_ENABLED: bool = True
    # Only the same question or a paraphrase may hit. Measured with bge-small on one question:
    # paraphrase 0.997, different capitals/punctuation 0.987, a changed number 0.964, an added
    # "and how do I claim it" 0.966. At 0.98 the last two miss and run a normal search.
    SEMANTIC_CACHE_THRESHOLD: float = 0.98
    SEMANTIC_CACHE_TTL_HOURS: int = 24


settings = Settings()  # type: ignore[call-arg]
