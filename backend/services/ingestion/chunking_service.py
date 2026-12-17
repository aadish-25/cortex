from dataclasses import dataclass
import re
from typing import List, Optional

from backend.core.config import settings
from backend.services.ingestion.ingestion_service import ParsedSection


@dataclass
class DocumentChunk:
    text: str
    section: str
    page_number: Optional[int]
    citation: str
    stamped_content: str  # Vector-ready content with D6 identity header


def _section_without_title(section: str, title: str) -> str:
    """Drops a leading path part that only repeats the document title ("Policy > Notice" in "Policy")."""
    first, separator, rest = section.partition(" > ")

    def words(value: str) -> str:
        return " ".join(re.findall(r"\w+", value.lower()))

    return rest if separator and words(first) == words(title) else section


def stamp_identity_header(title: str, version: int, department: str, section: str, text: str) -> str:
    """
    Prepends Contextual Identity Header to anchor the chunk mathematically (Decision D6).
    """
    section = _section_without_title(section, title)
    header = f"[Document: {title} | Version: {version} | Department: {department} | Section: {section}]"
    return f"{header}\n\n{text}"


def _split_long_unit_on_words(unit: str, chunk_size: int) -> List[str]:
    """Splits an oversized unit cleanly on whitespace boundaries without cutting words."""
    parts: List[str] = []
    remaining = unit.strip()
    while len(remaining) > chunk_size:
        split_at = remaining.rfind(" ", 0, chunk_size + 1)
        if split_at <= 0:
            # Single unspaced token exceeding chunk_size: hard split only when no space exists
            split_at = chunk_size
        piece = remaining[:split_at].strip()
        if piece:
            parts.append(piece)
        remaining = remaining[split_at:].strip()
    if remaining:
        parts.append(remaining)
    return parts


def _split_into_semantic_units(raw_text: str, chunk_size: int) -> List[str]:
    """
    Splits section text along structural paragraphs and markdown blocks first,
    then sentence boundaries, and only falls back to whitespace splitting if a
    single sentence exceeds `chunk_size`.
    """
    units: List[str] = []
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", raw_text) if p.strip()]
    for para in paragraphs:
        if len(para) <= chunk_size:
            units.append(para)
            continue
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", para) if s.strip()]
        for sent in sentences:
            if len(sent) <= chunk_size:
                units.append(sent)
            else:
                units.extend(_split_long_unit_on_words(sent, chunk_size))
    return units


def chunk_sections(
    sections: List[ParsedSection],
    title: str,
    version: int,
    department: str,
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
) -> List[DocumentChunk]:
    """
    Splits parsed sections along semantic paragraph, sentence, and word boundaries
    with bounded sentence/unit overlap (never slicing mid-word), and prepends
    Decision D6 Contextual Identity Headers. Sizes default to
    settings.CHUNK_SIZE_CHARS / CHUNK_OVERLAP_CHARS.
    """
    if chunk_size is None:
        chunk_size = settings.CHUNK_SIZE_CHARS
    if chunk_overlap is None:
        chunk_overlap = settings.CHUNK_OVERLAP_CHARS
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    # Guard against degenerate or infinite overlap configurations
    effective_overlap = max(0, min(chunk_overlap, max(0, chunk_size // 4)))

    chunks: List[DocumentChunk] = []

    for section_info in sections:
        raw_text = (section_info.text or "").strip()
        if not raw_text:
            continue
        page_num = section_info.page_number
        section_name = section_info.section
        citation_str = section_info.get_citation_label(title)

        if len(raw_text) <= chunk_size:
            stamped = stamp_identity_header(title, version, department, section_name, raw_text)
            chunks.append(
                DocumentChunk(
                    text=raw_text,
                    section=section_name,
                    page_number=page_num,
                    citation=citation_str,
                    stamped_content=stamped,
                )
            )
            continue

        units = _split_into_semantic_units(raw_text, chunk_size)
        if not units:
            continue

        current_units: List[str] = []
        current_len = 0

        for unit in units:
            separator = "\n\n" if ("\n" in unit or (current_units and "\n" in current_units[-1])) else " "
            added_len = len(unit) + (len(separator) if current_units else 0)

            if current_units and current_len + added_len > chunk_size:
                chunk_text = "\n\n".join(current_units) if any("\n" in u for u in current_units) else " ".join(current_units)
                chunk_text = chunk_text.strip()
                if chunk_text:
                    stamped = stamp_identity_header(title, version, department, section_name, chunk_text)
                    chunks.append(
                        DocumentChunk(
                            text=chunk_text,
                            section=section_name,
                            page_number=page_num,
                            citation=citation_str,
                            stamped_content=stamped,
                        )
                    )

                # Carry trailing whole units up to effective_overlap without cutting words
                overlap_units: List[str] = []
                overlap_len = 0
                if effective_overlap > 0:
                    for prev_unit in reversed(current_units):
                        candidate_len = overlap_len + len(prev_unit) + (1 if overlap_units else 0)
                        if candidate_len <= effective_overlap and candidate_len + len(unit) + 1 <= chunk_size:
                            overlap_units.insert(0, prev_unit)
                            overlap_len = candidate_len
                        else:
                            break
                current_units = overlap_units + [unit]
                current_len = len(" ".join(current_units))
            else:
                current_units.append(unit)
                current_len += added_len

        if current_units:
            chunk_text = "\n\n".join(current_units) if any("\n" in u for u in current_units) else " ".join(current_units)
            chunk_text = chunk_text.strip()
            if chunk_text:
                stamped = stamp_identity_header(title, version, department, section_name, chunk_text)
                chunks.append(
                    DocumentChunk(
                        text=chunk_text,
                        section=section_name,
                        page_number=page_num,
                        citation=citation_str,
                        stamped_content=stamped,
                    )
                )

    return chunks
