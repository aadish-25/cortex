"""Encryption at rest for secrets the admin enters in the app (connector tokens).

Nobody has to set anything up: on first use Cortex makes a random Fernet key and keeps it in
storage/secrets/connector.key (git-ignored, outside anything the web server serves, readable by the
owner only where the OS allows). CONNECTOR_SECRETS_KEY in .env, when set, is used instead, e.g. to
share one key between several backend machines.

The key is its own key, not derived from JWT_SECRET_KEY, so rotating the login signing key never
makes stored tokens unreadable, and leaking one key does not expose the other. It is never stored in
the database next to the data it protects. Decrypted values live only in server memory; they are
never returned to the browser or logged.
"""
import json
import logging
import os
import threading
from pathlib import Path
from typing import Any, Dict, Optional

from cryptography.fernet import Fernet, InvalidToken

from backend.core.config import BASE_DIR, settings

logger = logging.getLogger(__name__)

KEY_FILE = BASE_DIR / "storage" / "secrets" / "connector.key"
_lock = threading.Lock()


class SecretKeyMissingError(RuntimeError):
    """No usable key (the key file cannot be made or read), or stored secrets were made with another key."""


def _key_file() -> Path:
    return Path(os.getenv("CONNECTOR_SECRETS_KEY_FILE") or KEY_FILE)


def _managed_key() -> str:
    """The key Cortex keeps for itself; made once, on first use."""
    path = _key_file()
    with _lock:
        try:
            if path.exists():
                return path.read_text(encoding="ascii").strip()
            path.parent.mkdir(parents=True, exist_ok=True)
            key = Fernet.generate_key().decode("ascii")
            # Created owner-only (0600 on POSIX); never overwrite a key another process just made.
            fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w", encoding="ascii") as handle:
                handle.write(key)
            logger.info("Created the connector secrets key file.")
            return key
        except FileExistsError:
            return path.read_text(encoding="ascii").strip()
        except OSError as exc:
            raise SecretKeyMissingError("Cortex could not create its key for connector secrets.") from exc


def _fernet(key: Optional[str] = None) -> Fernet:
    raw = (key if key is not None else (settings.CONNECTOR_SECRETS_KEY or "").strip() or _managed_key()).strip()
    if not raw:
        raise SecretKeyMissingError("No key for connector secrets.")
    try:
        return Fernet(raw.encode("ascii"))
    except (ValueError, TypeError) as exc:
        raise SecretKeyMissingError("The key for connector secrets is not a valid Fernet key.") from exc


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
        raise SecretKeyMissingError("Saved connector secrets were made with a different key.") from exc
