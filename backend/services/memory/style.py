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
    """Only what the user explicitly asked to change. "unchanged" is the normal value.

    Each field has an explicit "unchanged" option: the structured-output schema makes every field
    required, so a nullable field got filled with a guess (a "hi" read as casual tone)."""

    length: Literal["unchanged", "concise", "balanced", "detailed"] = Field(
        default="unchanged",
        description="unchanged unless the user said they ALWAYS want shorter or longer answers. A word count for one question is not a preference.",
    )
    format: Literal["unchanged", "auto", "bullets", "prose"] = Field(
        default="unchanged",
        description="unchanged unless the user said how they want answers formatted from now on.",
    )
    tone: Literal["unchanged", "neutral", "casual", "formal"] = Field(
        default="unchanged",
        description="unchanged unless the user explicitly asked for a tone. Never infer tone from how they write.",
    )
    applies_from_now_on: bool = Field(
        default=False,
        description=(
            "true only if the user said this should apply to future answers (always, from now on, in general, "
            "I prefer, I like). false when it is about one answer: 'detailed' or 'shorter' right after an answer, "
            "'in 120 words', 'explain that in bullets', 'give the last one in detail'."
        ),
    )
    add_notes: List[str] = Field(
        default_factory=list,
        description="Other lasting answer-format wishes in a few words each, e.g. 'include code examples'.",
    )
    clear_notes: bool = Field(default=False, description="True only if the user asked to drop their other format wishes.")
    reset: bool = Field(default=False, description="True only if the user asked to go back to the default answer style.")

    def is_empty(self) -> bool:
        # A request about one answer is handled by that answer, never saved as a setting.
        if not self.applies_from_now_on:
            return True
        return (
            self.length == "unchanged" and self.format == "unchanged" and self.tone == "unchanged"
            and not self.add_notes and not self.clear_notes and not self.reset
        )


_LENGTH_RULES = {
    "concise": "Keep answers short unless the question asks for a length.",
    "balanced": "Be direct and concise.",
    "detailed": "Give thorough answers that explain the reasoning, unless the question asks for a length.",
}
_FORMAT_RULES = {
    "auto": "Use bullets only for lists of three or more items.",
    "bullets": (
        "The user likes bullet points: use them when an answer has several separate points. "
        "A short or one-line answer stays a plain sentence."
    ),
    "prose": "Write in short paragraphs; avoid bullet lists.",
}
_TONE_RULES = {
    "neutral": "",
    "casual": "Use a casual, friendly tone.",
    "formal": "Use a formal, professional tone.",
}


def _clean_note(note: str) -> str:
    # Notes end up in the system prompt: strip markup and keep them short.
    note = re.sub(r"<[^<>]*>", "", note or "")  # whole tags first, so "<b>x</b>" becomes "x"
    note = re.sub(r"[<>\[\]{}`]", "", note)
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
    if update.is_empty():
        return style
    if update.reset:
        style = ResponseStyle()
    data = style.model_dump()
    for field in ("length", "format", "tone"):
        value = getattr(update, field)
        if value and value != "unchanged":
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
    """Plain-English summary of the non-default parts, e.g. "bullet points; casual tone"."""
    return describe_change(ResponseStyle(), style) if style != ResponseStyle() else "default (no preferences set)"


def describe_change(old: ResponseStyle, new: ResponseStyle) -> str:
    """Names only what changed, e.g. "bullet points", so the confirmation never lists unchanged fields."""
    words = {"bullets": "bullet points", "prose": "paragraphs instead of bullets", "auto": "default formatting",
             "concise": "shorter answers", "detailed": "more detailed answers", "balanced": "default length",
             "casual": "casual tone", "formal": "formal tone", "neutral": "default tone"}
    parts = [words[getattr(new, f)] for f in ("format", "length", "tone") if getattr(new, f) != getattr(old, f)]
    parts += [n for n in new.notes if n not in old.notes]
    if old.notes and not new.notes:
        parts.append("cleared other format wishes")
    return ", ".join(parts) or "no change"
