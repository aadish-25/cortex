from datetime import datetime, timezone
from typing import ClassVar
import uuid

from sqlalchemy import JSON, Column
from sqlmodel import Field, SQLModel


class UserResponseStyle(SQLModel, table=True):
    """
    One row per user: how they want answers written. Typed fields, not free-text memories, so the
    system prompt can be built from them by code (backend/services/memory/style.py).
    """

    __tablename__: ClassVar[str] = "user_response_styles"

    user_id: uuid.UUID = Field(foreign_key="users.id", primary_key=True)
    length: str = Field(default="balanced")   # concise | balanced | detailed
    format: str = Field(default="auto")       # auto | bullets | prose
    tone: str = Field(default="neutral")      # neutral | casual | formal
    notes: list = Field(default_factory=list, sa_column=Column(JSON, nullable=False, default=list))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
