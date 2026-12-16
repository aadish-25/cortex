"""Encryption at rest for secrets the admin enters in the app (connector tokens).

The key is CONNECTOR_SECRETS_KEY in .env: a Fernet key, made once with
    python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
It is deliberately its own key, not derived from JWT_SECRET_KEY, so rotating the login signing key
never makes stored tokens unreadable, and leaking one key does not expose the other.

Without the key nothing secret can be saved (the API says so); secrets from .env keep working.
Decrypted values live only in server memory; they are never returned to the browser or logged.
"""
import json
from typing import Any, Dict, Optional

from cryptography.fernet import Fernet, InvalidToken

from backend.core.config import settings


class SecretKeyMissingError(RuntimeError):
    """CONNECTOR_SECRETS_KEY is not set (or is not a valid Fernet key)."""


def _fernet(key: Optional[str] = None) -> Fernet:
    raw = (key if key is not None else settings.CONNECTOR_SECRETS_KEY or "").strip()
    if not raw:
        raise SecretKeyMissingError(
            "Saving connector secrets needs CONNECTOR_SECRETS_KEY in .env (a Fernet key). "
            "Settings from .env keep working without it."
        )
    try:
        return Fernet(raw.encode("ascii"))
    except (ValueError, TypeError) as exc:
        raise SecretKeyMissingError("CONNECTOR_SECRETS_KEY is not a valid Fernet key.") from exc


def is_available() -> bool:
    try:
        _fernet()
        return True
    except SecretKeyMissingError:
        return False


def encrypt(values: Dict[str, Any], key: Optional[str] = None) -> str:
    return _fernet(key).encrypt(json.dumps(values).encode("utf-8")).decode("ascii")


def decrypt(token: Optional[str], key: Optional[str] = None) -> Dict[str, Any]:
    """{} for nothing stored. Raises SecretKeyMissingError when the key is missing or wrong."""
    if not token:
        return {}
    try:
        return json.loads(_fernet(key).decrypt(token.encode("ascii")).decode("utf-8"))
    except InvalidToken as exc:
        raise SecretKeyMissingError("Stored connector secrets cannot be read with the current CONNECTOR_SECRETS_KEY.") from exc
