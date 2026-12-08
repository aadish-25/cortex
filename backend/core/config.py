from pathlib import Path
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
    REDIS_URL: str
    QDRANT_URL: str
    QDRANT_API_KEY: str = ""
    JWT_SECRET_KEY: str
    JWT_ALGORITHM: str
    CORTEX_BOOTSTRAP_ADMIN_PASSWORD: str = ""
    # Provider Multi-Key Rotation Pools (Priority: Groq -> OpenRouter -> Gemini)
    GROQ_API_KEYS: str = ""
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

    # External MCP Integrations (Phase 6)
    GITHUB_API_TOKEN: str = ""
    GITHUB_DEFAULT_REPO: str = ""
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
    LLM_RATE_LIMIT_MAX_WAIT_S: float = 1.5

    # Account and abuse limits
    DEFAULT_ORGANIZATION_PASSWORD: str = "REDACTED_DEFAULT_PASSWORD"  # override in .env; users must change it on first login
    LOGIN_RATE_LIMIT_ATTEMPTS: int = 10       # per client IP + identifier
    LOGIN_RATE_LIMIT_WINDOW_S: int = 300
    CHAT_RATE_LIMIT_MESSAGES: int = 30        # per user
    CHAT_RATE_LIMIT_WINDOW_S: int = 60
    MAX_CHAT_MESSAGE_CHARS: int = 8000
    ENFORCE_REQUEST_LIMITS_IN_TESTS: bool = False

    # Internal pipeline constants
    QDRANT_COLLECTION: str = "cortex_documents"
    QDRANT_USER_MEMORIES_COLLECTION: str = "cortex_user_memories"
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


settings = Settings()  # type: ignore[call-arg]
