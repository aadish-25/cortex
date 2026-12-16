"""Connector settings an admin saved in the app, with .env as the fallback.

Connectors read their settings through `connector_store.value(name, key, env_default)`: a value saved
on the Connectors page wins, otherwise the .env value is used, so nothing changes until an admin
saves something. Reads are synchronous (from an in-memory snapshot) because connectors check
`is_configured` in plain functions; `refresh()` reloads the snapshot from the database and runs at
the start of every chat turn and on every Connectors page request (cheap: one small table, reloaded
at most every few seconds).

Secrets are decrypted only into this snapshot. They are never logged, never put in a trace and
never returned by the API: the API reports only whether a secret is set and where it comes from.
"""
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional

from sqlmodel import select

from backend.core import secret_box

logger = logging.getLogger(__name__)

REFRESH_SECONDS = 5.0


@dataclass
class _Saved:
    enabled: bool = True
    settings: Dict[str, Any] = field(default_factory=dict)
    secrets: Dict[str, str] = field(default_factory=dict)
    # The secrets could not be decrypted (key missing or changed): the connector is broken, not empty.
    secrets_unreadable: bool = False
    updated_at: Optional[datetime] = None


class ConnectorStore:
    def __init__(self) -> None:
        self._saved: Dict[str, _Saved] = {}
        self._loaded_at = 0.0
        # Last "Test connection" result per connector: {"ok": bool, "message": str, "at": iso}.
        self.last_test: Dict[str, Dict[str, Any]] = {}

    # ---------- reading ----------

    def value(self, name: str, key: str, env_default: Any = "") -> Any:
        saved = self._saved.get(name)
        if saved is not None:
            for bag in (saved.secrets, saved.settings):
                v = bag.get(key)
                if v not in (None, ""):
                    return v
        return env_default

    def source(self, name: str, key: str, env_default: Any = "") -> str:
        """Where a field's value comes from: 'saved', 'env' or 'unset'."""
        saved = self._saved.get(name)
        if saved is not None and (saved.secrets.get(key) not in (None, "") or saved.settings.get(key) not in (None, "")):
            return "saved"
        return "env" if env_default not in (None, "", {}, []) else "unset"

    def is_enabled(self, name: str) -> bool:
        saved = self._saved.get(name)
        return True if saved is None else saved.enabled

    def has_saved(self, name: str) -> bool:
        return name in self._saved

    def secrets_unreadable(self, name: str) -> bool:
        saved = self._saved.get(name)
        return bool(saved and saved.secrets_unreadable)

    # ---------- loading ----------

    async def refresh(self, force: bool = False) -> None:
        if not force and time.monotonic() - self._loaded_at < REFRESH_SECONDS:
            return
        from backend.db.database import async_session
        from backend.models.connector_setting import ConnectorSetting

        try:
            async with async_session() as session:
                rows = (await session.execute(select(ConnectorSetting))).scalars().all()
        except Exception as exc:
            # Table missing (migration not run) or DB down: keep the last snapshot, .env still works.
            logger.warning("Could not load connector settings; using the last known ones: %s", type(exc).__name__)
            self._loaded_at = time.monotonic()
            return
        self.load_rows(rows)

    def load_rows(self, rows: Iterable[Any]) -> None:
        saved: Dict[str, _Saved] = {}
        for row in rows:
            entry = _Saved(enabled=bool(row.enabled), updated_at=row.updated_at)
            try:
                entry.settings = json.loads(row.settings_json or "{}")
            except ValueError:
                entry.settings = {}
            try:
                entry.secrets = secret_box.decrypt(row.secrets_encrypted)
            except secret_box.SecretKeyMissingError:
                entry.secrets_unreadable = bool(row.secrets_encrypted)
                logger.error("Saved secrets for connector '%s' cannot be decrypted (check CONNECTOR_SECRETS_KEY).", row.name)
            saved[row.name] = entry
        self._saved = saved
        self._loaded_at = time.monotonic()

    # ---------- writing (admin only; callers check the role) ----------

    async def save(
        self,
        name: str,
        user_id: Optional[uuid.UUID],
        settings: Optional[Dict[str, Any]] = None,
        secrets: Optional[Dict[str, str]] = None,
        clear: Iterable[str] = (),
        enabled: Optional[bool] = None,
    ) -> List[str]:
        """Merges the given fields into what is saved. Empty secret values mean "keep the saved
        one" (the browser never has it); `clear` removes fields so .env applies again.
        Returns the names of the fields that changed (never their values), for the audit log."""
        from backend.db.database import async_session
        from backend.models.connector_setting import ConnectorSetting

        secrets = {k: v for k, v in (secrets or {}).items() if v not in (None, "")}
        clear = set(clear)
        async with async_session() as session:
            row = await session.get(ConnectorSetting, name)
            if row is None:
                row = ConnectorSetting(name=name)
            current_settings = json.loads(row.settings_json or "{}")
            current_secrets = secret_box.decrypt(row.secrets_encrypted) if (secrets or clear) and row.secrets_encrypted else {}
            changed: List[str] = []
            for k, v in (settings or {}).items():
                if current_settings.get(k) != v:
                    current_settings[k] = v
                    changed.append(k)
            for k, v in secrets.items():
                current_secrets[k] = v
                changed.append(k)
            for k in clear:
                if k in current_settings or k in current_secrets:
                    current_settings.pop(k, None)
                    current_secrets.pop(k, None)
                    changed.append(k)
            if secrets or (clear and row.secrets_encrypted):
                row.secrets_encrypted = secret_box.encrypt(current_secrets) if current_secrets else None
            row.settings_json = json.dumps(current_settings)
            if enabled is not None and row.enabled != enabled:
                row.enabled = enabled
                changed.append("enabled")
            row.updated_by = user_id
            row.updated_at = datetime.now(timezone.utc)
            session.add(row)
            await session.commit()
        await self.refresh(force=True)
        self.last_test.pop(name, None)
        return changed

    async def remove(self, name: str) -> bool:
        from backend.db.database import async_session
        from backend.models.connector_setting import ConnectorSetting

        async with async_session() as session:
            row = await session.get(ConnectorSetting, name)
            if row is None:
                return False
            await session.delete(row)
            await session.commit()
        await self.refresh(force=True)
        self.last_test.pop(name, None)
        return True


connector_store = ConnectorStore()
