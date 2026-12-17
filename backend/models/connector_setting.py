from datetime import datetime, timezone
from typing import ClassVar, Optional
import uuid

from sqlalchemy import Column, DateTime, Text
from sqlmodel import Field, SQLModel


class ConnectorSetting(SQLModel, table=True):
    """Settings an admin saved for one connector. Anything not saved falls back to .env.

    `secrets_encrypted` is a Fernet token (backend/core/secret_box.py) of a JSON object; it is never
    sent to the browser. `settings_json` holds the non-secret fields.
    """
    __tablename__: ClassVar[str] = "connector_settings"

    name: str = Field(primary_key=True, description="Connector name, e.g. 'jira'")
    enabled: bool = Field(default=True)
    settings_json: str = Field(default="{}", sa_column=Column(Text, nullable=False, server_default="{}"))
    secrets_encrypted: Optional[str] = Field(default=None, sa_column=Column(Text, nullable=True))
    updated_by: Optional[uuid.UUID] = Field(default=None, nullable=True)
    updated_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        sa_column=Column(DateTime(timezone=True), nullable=False),
    )
