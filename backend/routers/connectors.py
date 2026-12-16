"""Admin Connectors page API: list, save, test, switch on/off and remove connector settings.

Every connector comes from the executor registry (its descriptor lists the fields and a test), so a
new connector shows up here with no change to this file or the UI.

Secrets are write-only: responses only say whether each secret is set and where it comes from
(saved here / .env / unset). They are never returned, logged or put in the audit details, which list
the names of the changed fields only.
"""
from datetime import datetime, timezone
import json
import logging
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from backend.core import secret_box
from backend.core.config import settings
from backend.core.security import require_roles
from backend.db.database import get_db
from backend.models.enums import AuditCategory, Role
from backend.models.user import User
from backend.services.auth.audit_service import log_audit_event

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/admin/connectors", tags=["admin"])
_require_admin = require_roles(Role.ADMIN)


class FieldInfo(BaseModel):
    key: str
    label: str
    secret: bool
    required: bool
    kind: str
    help: str
    advanced: bool = False
    # Non-secret fields only; a secret's value is never sent.
    value: Optional[Any] = None
    is_set: bool
    source: str  # saved | env | unset


class ConnectorAdminInfo(BaseModel):
    name: str
    label: str
    enabled: bool
    status: str  # not_set_up | connected | error | disabled | set_up
    status_message: Optional[str] = None
    last_test_at: Optional[str] = None
    has_saved_settings: bool
    fields: List[FieldInfo]


class ConnectorListResponse(BaseModel):
    encryption_ready: bool
    connectors: List[ConnectorAdminInfo]


class ConnectorSaveRequest(BaseModel):
    settings: Dict[str, Any] = Field(default_factory=dict, description="Non-secret fields to save")
    secrets: Dict[str, str] = Field(default_factory=dict, description="Secret fields to save; empty = keep saved")
    clear: List[str] = Field(default_factory=list, description="Fields to remove, so .env applies again")
    enabled: Optional[bool] = None


class ConnectorEnableRequest(BaseModel):
    enabled: bool


class ConnectorTestResponse(BaseModel):
    ok: bool
    message: str
    tested_at: str


def _connectors():
    from backend.services.executors import CONNECTORS
    return CONNECTORS


def _get(name: str):
    c = _connectors().get(name)
    if c is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Unknown connector '{name}'.")
    return c


def _env_value(env: Optional[str]) -> Any:
    return getattr(settings, env, "") if env else ""


def _info(c) -> ConnectorAdminInfo:
    from backend.services.integrations.connector_store import connector_store

    fields: List[FieldInfo] = []
    for f in c.fields:
        env_val = _env_value(f.env)
        current = connector_store.value(c.name, f.key, env_val)
        fields.append(FieldInfo(
            key=f.key, label=f.label, secret=f.secret, required=f.required, kind=f.kind, help=f.help, advanced=f.advanced,
            value=None if f.secret else current,
            is_set=current not in (None, "", {}, []),
            source=connector_store.source(c.name, f.key, env_val),
        ))
    enabled = connector_store.is_enabled(c.name)
    try:
        configured = bool(c.is_configured())
    except Exception:
        configured = False
    test = connector_store.last_test.get(c.name)
    if connector_store.secrets_unreadable(c.name):
        state, msg = "error", "Saved tokens can no longer be read (the secrets key changed). Enter them again."
    elif not enabled:
        state, msg = "disabled", None
    elif not configured:
        state, msg = "not_set_up", None
    elif test is not None:
        state, msg = ("connected" if test["ok"] else "error"), test["message"]
    else:
        state, msg = "set_up", "Not tested yet."
    return ConnectorAdminInfo(
        name=c.name, label=c.label, enabled=enabled, status=state, status_message=msg,
        last_test_at=test["at"] if test else None, has_saved_settings=connector_store.has_saved(c.name),
        fields=fields,
    )


def _validate(c, body: ConnectorSaveRequest) -> None:
    by_key = {f.key: f for f in c.fields}
    for key in list(body.settings) + list(body.secrets) + list(body.clear):
        if key not in by_key:
            raise HTTPException(status_code=422, detail=f"'{key}' is not a field of {c.label}.")
    for key in body.settings:
        if by_key[key].secret:
            raise HTTPException(status_code=422, detail=f"'{key}' is a secret; send it in `secrets`.")
    for key in body.secrets:
        if not by_key[key].secret:
            raise HTTPException(status_code=422, detail=f"'{key}' is not a secret; send it in `settings`.")
    for key, value in body.settings.items():
        f = by_key[key]
        if f.kind == "json" and value not in (None, ""):
            if isinstance(value, str):
                try:
                    body.settings[key] = value = json.loads(value)
                except ValueError:
                    raise HTTPException(status_code=422, detail=f"{f.label} must be valid JSON.")
            if not isinstance(value, dict):
                raise HTTPException(status_code=422, detail=f"{f.label} must be a JSON object.")
        elif f.kind == "url" and value and not str(value).startswith(("https://", "http://")):
            raise HTTPException(status_code=422, detail=f"{f.label} must start with https://")


async def _audit(session: AsyncSession, admin: User, tag: str, details: Dict[str, Any], code: int = 200) -> None:
    await log_audit_event(session=session, event_tag=tag, category=AuditCategory.ADMIN, user_id=admin.id,
                          status_code=code, details=json.dumps(details))


@router.get("", response_model=ConnectorListResponse)
async def list_connectors(_admin: User = Depends(_require_admin)):
    from backend.services.integrations.connector_store import connector_store

    await connector_store.refresh(force=True)
    return ConnectorListResponse(
        encryption_ready=secret_box.is_available(),
        connectors=[_info(c) for c in _connectors().values()],
    )


@router.put("/{name}", response_model=ConnectorAdminInfo)
async def save_connector(
    name: str,
    body: ConnectorSaveRequest,
    admin: User = Depends(_require_admin),
    session: AsyncSession = Depends(get_db),
):
    from backend.services.integrations.connector_store import connector_store

    c = _get(name)
    _validate(c, body)
    try:
        changed = await connector_store.save(
            name, admin.id, settings=body.settings, secrets=body.secrets, clear=body.clear, enabled=body.enabled,
        )
    except secret_box.SecretKeyMissingError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc))
    await _audit(session, admin, "CONNECTOR_UPDATED", {"connector": name, "fields_changed": sorted(set(changed))})
    return _info(c)


@router.post("/{name}/enabled", response_model=ConnectorAdminInfo)
async def set_connector_enabled(
    name: str,
    body: ConnectorEnableRequest,
    admin: User = Depends(_require_admin),
    session: AsyncSession = Depends(get_db),
):
    from backend.services.integrations.connector_store import connector_store

    c = _get(name)
    await connector_store.save(name, admin.id, enabled=body.enabled)
    await _audit(session, admin, "CONNECTOR_ENABLED" if body.enabled else "CONNECTOR_DISABLED", {"connector": name})
    return _info(c)


@router.post("/{name}/test", response_model=ConnectorTestResponse)
async def test_connector(
    name: str,
    admin: User = Depends(_require_admin),
    session: AsyncSession = Depends(get_db),
):
    from backend.services.integrations.connector_store import connector_store

    c = _get(name)
    await connector_store.refresh(force=True)
    if c.test is None:
        ok, message = False, "This connector has no connection test."
    else:
        try:
            ok, message = await c.test()
        except Exception as exc:
            logger.warning("Connector test for %s failed: %s", name, type(exc).__name__)
            ok, message = False, "The test failed unexpectedly."
    at = datetime.now(timezone.utc).isoformat()
    connector_store.last_test[name] = {"ok": ok, "message": message, "at": at}
    await _audit(session, admin, "CONNECTOR_TESTED", {"connector": name, "ok": ok}, 200 if ok else 502)
    return ConnectorTestResponse(ok=ok, message=message, tested_at=at)


@router.delete("/{name}", response_model=ConnectorAdminInfo)
async def remove_connector(
    name: str,
    admin: User = Depends(_require_admin),
    session: AsyncSession = Depends(get_db),
):
    """Removes everything saved for the connector here; .env values (if any) apply again."""
    from backend.services.integrations.connector_store import connector_store

    c = _get(name)
    removed = await connector_store.remove(name)
    await _audit(session, admin, "CONNECTOR_REMOVED", {"connector": name, "had_saved_settings": removed})
    return _info(c)
