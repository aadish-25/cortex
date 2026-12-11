"""Token counting shared by the LLM gateway, the planner and the context window builder."""

from typing import Any

_tiktoken_encoder: Any = None
_tiktoken_attempted: bool = False


def get_token_encoder() -> Any:
    global _tiktoken_encoder, _tiktoken_attempted
    if not _tiktoken_attempted:
        _tiktoken_attempted = True
        try:
            import tiktoken
            _tiktoken_encoder = tiktoken.get_encoding("cl100k_base")
        except Exception:
            _tiktoken_encoder = None
    return _tiktoken_encoder


def estimate_token_count(text: str) -> int:
    """Exact token counting via tiktoken (cl100k_base) with fast heuristic fallback."""
    if not text:
        return 0
    enc: Any = get_token_encoder()
    if enc is not None:
        try:
            return len(enc.encode(text, disallowed_special=()))
        except Exception:
            pass
    return max(1, int(len(text) / 3.8))
