import atexit
import json
import logging
from logging.handlers import QueueHandler, QueueListener, RotatingFileHandler
import os
import queue
import re
from pathlib import Path
import sys
import time
from typing import Any, Optional

from backend.core.config import BASE_DIR

LOGS_DIR = BASE_DIR / "logs"
GENERAL_LOGS_DIR = LOGS_DIR / "general"
TEST_LOGS_DIR = LOGS_DIR / "test"

# Ensure log directories exist
GENERAL_LOGS_DIR.mkdir(parents=True, exist_ok=True)
TEST_LOGS_DIR.mkdir(parents=True, exist_ok=True)

_is_configured = False

# Secrets never reach a log file. Provider SDK and httpx errors echo the full request URL (a Google
# API key travels as ?key=...) and sometimes headers, so every file handler formats through this.
_SECRET_PATTERNS = [
    re.compile(r"(?i)([?&](?:key|api_key|apikey|access_token|token|client_secret|refresh_token)=)[^&\s'\"]+"),
    re.compile(r"(?i)\b(authorization['\"]?\s*[:=]\s*['\"]?(?:bearer|token|basic)\s+)[^\s'\",]+"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{20,}"),
    re.compile(r"\b(?:gsk_|sk-or-v1-|sk-ant-|sk-|ghp_|gho_|ghs_|github_pat_|xox[baprs]-|tvly-|AIza|ya29\.)[A-Za-z0-9._-]{12,}"),
]


def redact_secrets(text: str) -> str:
    """Replaces API keys, bearer tokens and secret-bearing query parameters with a marker."""
    if not text:
        return text
    text = _SECRET_PATTERNS[0].sub(r"\1***", text)
    text = _SECRET_PATTERNS[1].sub(r"\1***", text)
    for pattern in _SECRET_PATTERNS[2:]:
        text = pattern.sub("***", text)
    return text


class RedactingFormatter(logging.Formatter):
    """A Formatter whose output (message, args and traceback) has secrets removed."""

    def format(self, record: logging.LogRecord) -> str:
        return redact_secrets(super().format(record))



def is_test_environment() -> bool:
    """Returns True if the current process is running under a test runner (pytest/eval)."""
    return (
        "pytest" in sys.modules
        or "PYTEST_CURRENT_TEST" in os.environ
        or os.environ.get("CORTEX_ENV") == "test"
        or os.environ.get("CORTEX_LOG_MODE") == "test"
    )


def get_active_log_dir() -> Path:
    """Selects test or general log directory based on execution context."""
    return TEST_LOGS_DIR if is_test_environment() else GENERAL_LOGS_DIR


def setup_logging(mode: Optional[str] = None) -> None:
    """
    Initializes enterprise logging with:
    1. Console Handler: Clean, readable logs streamed to terminal/run.py
    2. Main App/Test File Handler: Rotating log of all system warnings, errors, info
    3. Dedicated LLM File Handler: Isolated log recording every single prompt, token count, and LLM output
    """
    global _is_configured
    if _is_configured and mode is None:
        return

    target_dir = TEST_LOGS_DIR if (mode == "test" or is_test_environment()) else GENERAL_LOGS_DIR
    main_log_name = "test_runs.log" if target_dir == TEST_LOGS_DIR else "app.log"
    main_log_path = target_dir / main_log_name

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)

    # Avoid duplicate handlers if reconfigured
    for handler in list(root_logger.handlers):
        if isinstance(handler, RotatingFileHandler):
            root_logger.removeHandler(handler)

    # Standard rotating file handler (10 MB per file, up to 5 backups)
    file_formatter = RedactingFormatter(
        "%(asctime)s | %(levelname)-8s | [%(name)s:%(lineno)d] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler = RotatingFileHandler(
        str(main_log_path),
        maxBytes=10 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(file_formatter)
    root_logger.addHandler(file_handler)

    # Suppress verbose noisy third-party loggers
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("litellm").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)

    _is_configured = True


def log_llm_interaction(
    provider: str,
    model: str,
    user_prompt: str,
    response_content: Any,
    system_prompt: Optional[str] = None,
    api_key_masked: Optional[str] = None,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    latency_ms: float = 0.0,
    status: str = "SUCCESS",
    caller: Optional[str] = None,
    estimated_cost: float = 0.0,
    transparency_badge: str = "EXACT_PUBLISHED",
) -> None:
    """
    Structured log line per LLM call (provider, model, latency, tokens, cost, status, caller).

    Prompts and responses are NOT written by default: they contain retrieved confidential
    chunks, user messages, memories and the user's name/email. Set LOG_LLM_PROMPTS=true in .env
    to include them while debugging. The file rotates (LLM_LOG_MAX_BYTES x LLM_LOG_BACKUP_COUNT)
    and is written by a background thread, so a call never waits on disk I/O.
    """
    from backend.core.config import settings

    llm_logger = _get_llm_call_logger()
    if llm_logger is None:
        return

    total_tokens = prompt_tokens + completion_tokens
    entry = (
        f"provider={provider} model={model} key={api_key_masked or 'N/A'} latency_ms={latency_ms:.1f} "
        f"status={status} caller={caller or 'LLMService'} tokens={prompt_tokens}+{completion_tokens}={total_tokens} "
        f"est_cost=${estimated_cost:.6f} [{transparency_badge}]"
    )

    if settings.LOG_LLM_PROMPTS:
        if hasattr(response_content, "model_dump_json"):
            formatted_output = response_content.model_dump_json(indent=2)
        elif isinstance(response_content, (dict, list)):
            formatted_output = json.dumps(response_content, indent=2)
        else:
            formatted_output = str(response_content).strip()
        sub_delimiter = "-" * 80
        entry += (
            f"\n{sub_delimiter}\nSYSTEM PROMPT:\n{system_prompt.strip() if system_prompt else 'None'}\n"
            f"{sub_delimiter}\nUSER PROMPT:\n{user_prompt.strip()}\n"
            f"{sub_delimiter}\nRESPONSE OUTPUT:\n{formatted_output}\n{'=' * 80}"
        )

    llm_logger.info(entry)


_LLM_CALL_LOGGER: Optional[logging.Logger] = None
_LLM_CALL_LISTENER: Optional[QueueListener] = None


def _get_llm_call_logger() -> Optional[logging.Logger]:
    """Lazily builds the rotating, queue-backed logger for LLM call records."""
    global _LLM_CALL_LOGGER, _LLM_CALL_LISTENER
    if _LLM_CALL_LOGGER is not None:
        return _LLM_CALL_LOGGER
    from backend.core.config import settings

    try:
        target_dir = get_active_log_dir()
        target_dir.mkdir(parents=True, exist_ok=True)
        llm_log_name = "test_llm_calls.log" if target_dir == TEST_LOGS_DIR else "llm_calls.log"
        file_handler = RotatingFileHandler(
            target_dir / llm_log_name,
            maxBytes=settings.LLM_LOG_MAX_BYTES,
            backupCount=settings.LLM_LOG_BACKUP_COUNT,
            encoding="utf-8",
        )
        file_handler.setFormatter(RedactingFormatter("[%(asctime)s UTC] %(message)s"))
        file_handler.formatter.converter = time.gmtime  # type: ignore[union-attr]
        log_queue: "queue.SimpleQueue[logging.LogRecord]" = queue.SimpleQueue()
        listener = QueueListener(log_queue, file_handler, respect_handler_level=False)
        listener.start()
        atexit.register(listener.stop)

        llm_logger = logging.getLogger("cortex.llm_calls")
        llm_logger.setLevel(logging.INFO)
        llm_logger.propagate = False  # never echo prompts to the console or app log
        llm_logger.handlers = [QueueHandler(log_queue)]
        _LLM_CALL_LOGGER, _LLM_CALL_LISTENER = llm_logger, listener
    except Exception as e:
        logging.getLogger(__name__).warning("LLM call log unavailable: %s", e)
        return None
    return _LLM_CALL_LOGGER
