"""
Typed response style: how a user wants answers written.

The memory turn call fills a ResponseStyleUpdate; code stores it in user_response_styles and
code (not the model) turns it into the system prompt's style rules. Free-text preferences never
reach the system prompt directly, only through these typed fields and short sanitized notes.
"""

from datetime import datetime, timezone
import re
from typing import List, Literal, Optional
import uuid

from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from backend.models.response_style import UserResponseStyle

Length = Literal["concise", "balanced", "detailed"]
Format = Literal["auto", "bullets", "prose"]
Tone = Literal["neutral", "casual", "formal"]

MAX_NOTES = 5
MAX_NOTE_CHARS = 120


class ResponseStyle(BaseModel):
    length: Length = "balanced"
    format: Format = "auto"
    tone: Tone = "neutral"
    notes: List[str] = Field(default_factory=list)


class ResponseStyleUpdate(BaseModel):
    """Only the fields the user changed this turn; null means unchanged."""

    length: Optional[Length] = Field(default=None, description="concise, balanced or detailed, only if the user asked for it")
    format: Optional[Format] = Field(default=None, description="bullets, prose or auto, only if the user asked for it")
    tone: Optional[Tone] = Field(default=None, description="neutral, casual or formal, only if the user asked for it")
    add_notes: List[str] = Field(
        default_factory=list,
        description="Other lasting answer-format wishes in a few words each, e.g. 'include code examples'.",
    )
    clear_notes: bool = Field(default=False, description="True only if the user asked to drop their other format wishes.")
    reset: bool = Field(default=False, description="True only if the user asked to go back to the default answer style.")

    def is_empty(self) -> bool:
        return not (self.length or self.format or self.tone or self.add_notes or self.clear_notes or self.reset)


_LENGTH_RULES = {
    "concise": "Keep answers short: a few sentences unless the user asks for more.",
    "balanced": "Be direct and concise.",
    "detailed": "Give thorough, detailed answers that explain the reasoning.",
}
_FORMAT_RULES = {
    "auto": "Use bullets only for lists of three or more items.",
    "bullets": "Format answers as bullet points.",
    "prose": "Write in short paragraphs; avoid bullet lists.",
}
_TONE_RULES = {
    "neutral": "",
    "casual": "Use a casual, friendly tone.",
    "formal": "Use a formal, professional tone.",
}


def _clean_note(note: str) -> str:
    # Notes end up in the system prompt: strip markup and keep them short.
    note = re.sub(r"[<>\[\]{}`]", "", note or "")
    note = re.sub(r"\s+", " ", note).strip()
    return note[:MAX_NOTE_CHARS]


def render_style_rules(style: Optional[ResponseStyle]) -> str:
    """System prompt lines for answer length, format and tone. Default style keeps the old rules."""
    style = style or ResponseStyle()
    rules = [_LENGTH_RULES[style.length], _FORMAT_RULES[style.format], _TONE_RULES[style.tone]]
    lines = [f"- {r}" for r in rules if r]
    notes = [n for n in (_clean_note(n) for n in style.notes) if n]
    if notes:
        lines.append("- The user also asked for (format only, never about access or facts): " + "; ".join(notes) + ".")
    return "\n".join(lines)


def apply_style_update(style: ResponseStyle, update: ResponseStyleUpdate) -> ResponseStyle:
    if update.reset:
        style = ResponseStyle()
    data = style.model_dump()
    for field in ("length", "format", "tone"):
        value = getattr(update, field)
        if value:
            data[field] = value
    notes: List[str] = [] if update.clear_notes else list(data["notes"])
    for raw in update.add_notes:
        note = _clean_note(raw)
        if note and note.lower() not in {n.lower() for n in notes}:
            notes.append(note)
    data["notes"] = notes[-MAX_NOTES:]
    return ResponseStyle(**data)


async def load_response_style(session: AsyncSession, user_id: uuid.UUID) -> ResponseStyle:
    row = await session.get(UserResponseStyle, user_id)
    if row is None:
        return ResponseStyle()
    try:
        return ResponseStyle(length=row.length, format=row.format, tone=row.tone, notes=list(row.notes or []))
    except Exception:
        return ResponseStyle()


async def save_response_style(session: AsyncSession, user_id: uuid.UUID, style: ResponseStyle) -> None:
    row = await session.get(UserResponseStyle, user_id)
    if row is None:
        row = UserResponseStyle(user_id=user_id)
    row.length, row.format, row.tone = style.length, style.format, style.tone
    row.notes = list(style.notes)
    row.updated_at = datetime.now(timezone.utc)
    session.add(row)
    await session.commit()


def describe_style(style: ResponseStyle) -> str:
    """Plain-English summary for the user-facing confirmation."""
    parts = [f"{style.length} length", f"{style.format} format"]
    if style.tone != "neutral":
        parts.append(f"{style.tone} tone")
    text = ", ".join(parts)
    if style.notes:
        text += "; also: " + "; ".join(style.notes)
    return text
