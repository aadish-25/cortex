"""Secrets must never be written to a log file."""
import logging

from backend.core.logging_config import RedactingFormatter, redact_secrets


def test_redacts_query_string_keys_and_prefixed_tokens():
    url = "Client error '400' for url 'https://x.example/v3/files?q=a&key=abcdEFGH1234567890zzzz&alt=json'"
    out = redact_secrets(url)
    assert "abcdEFGH1234567890zzzz" not in out
    assert "key=***" in out and "q=a" in out and "alt=json" in out
    for token in (
        "gsk_" + "a1B2c3D4e5F6g7H8i9J0",
        "sk-or-v1-" + "a1b2c3d4e5f6a1b2c3d4",
        "AIza" + "SyA1b2c3D4e5F6g7H8i9J0k1L2m3N4",
        "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2",
        "ya29." + "a0AfH6SMBx1234567890abcdefgh",
    ):
        assert token not in redact_secrets(f"failed with {token} in header")


def test_redacts_bearer_and_authorization_headers():
    assert "abc123def456ghi789jkl012mno345" not in redact_secrets("Bearer abc123def456ghi789jkl012mno345")
    assert "s3cr3tvalue" not in redact_secrets("Authorization: Bearer s3cr3tvalue")


def test_plain_text_is_unchanged():
    msg = "Retrieved 5 chunks for query 'leave policy' in 412 ms"
    assert redact_secrets(msg) == msg


def test_formatter_redacts_args_and_tracebacks():
    fmt = RedactingFormatter("%(message)s")
    secret = "gsk_" + "a1B2c3D4e5F6g7H8i9J0"
    try:
        raise RuntimeError(f"boom {secret}")
    except RuntimeError:
        import sys
        record = logging.LogRecord("t", logging.ERROR, __file__, 1, "call failed: %s", (secret,), sys.exc_info())
    assert secret not in fmt.format(record)
