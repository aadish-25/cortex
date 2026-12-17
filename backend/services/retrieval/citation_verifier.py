"""
Citation Lexical & Factual Grounding Verifier

Verifies post-synthesis that every inline citation anchor `[N]` in the assistant response
references a valid retrieved evidence chunk and is substantiated by lexical overlap plus
numeric and named-entity grounding against chunk `N`'s passage text. A marker that fails is
removed from its sentence by `remove_unsupported_citations`; the sentence itself stays.
"""

from dataclasses import dataclass, field
import re
from typing import Any, Dict, List, Set, Tuple

_STOPWORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can",
    "could", "did", "do", "does", "for", "from", "had", "has", "have", "he",
    "her", "here", "his", "how", "i", "if", "in", "into", "is", "it", "its",
    "may", "more", "must", "no", "not", "of", "on", "or", "our", "out", "over",
    "per", "please", "should", "so", "some", "such", "than", "that", "the",
    "their", "them", "then", "there", "these", "they", "this", "to", "under",
    "up", "us", "was", "we", "were", "what", "when", "where", "which", "who",
    "will", "with", "would", "you", "your",
}

_CURRENCY_ABBREV_WORDS: Set[str] = {"rs"}
_CITATION_BRACKET_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
# The same marker with the spaces before it, so dropping "[2]" from "text [2]." leaves "text.".
_CITATION_WITH_SPACE_RE = re.compile(r"([ \t]*)\[(\d+(?:\s*,\s*\d+)*)\]")
_SENTENCE_BREAK_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\[])")
_HEADER_PREFIX_RE = re.compile(r"^\[Document:[^\]]+\]\s*")
_NUMBER_RE = re.compile(r"(?<![a-zA-Z0-9.])(\d+(?:\.\d+)?)(?=(?:[xX%]|st|nd|rd|th)?(?:\b|-)|$)")
_ACRONYM_ENTITY_RE = re.compile(r"\b[A-Z][A-Z0-9-]{1,}\b")
_CAMEL_CASE_RE = re.compile(r"^[A-Z][a-z]+[A-Z][a-zA-Z0-9]*$")
_CAPITALIZED_WORD_RE = re.compile(r"\b[A-Z][a-zA-Z0-9'-]{1,}\b")


@dataclass
class CitationVerificationResult:
    total_citations_checked: int
    supported_count: int
    unsupported_anchors: List[Dict[str, Any]] = field(default_factory=list)
    faithfulness_score: float = 1.0
    is_faithful: bool = True

    def model_dump(self) -> Dict[str, Any]:
        return {
            "total_citations_checked": self.total_citations_checked,
            "supported_count": self.supported_count,
            "unsupported_anchors": list(self.unsupported_anchors),
            "faithfulness_score": self.faithfulness_score,
            "is_faithful": self.is_faithful,
        }


def _tokenize_for_grounding(text: str) -> Set[str]:
    """Extracts normalized lowercase content tokens, stripping numeric commas (e.g., 2,500 -> 2500)."""
    if not text:
        return set()
    normalized = re.sub(r"(?<=\d),(?=\d)", "", text.lower())
    raw_tokens = re.findall(r"[a-z0-9]+", normalized)
    return {tok for tok in raw_tokens if len(tok) >= 2 and tok not in _STOPWORDS}


def _extract_normalized_numbers(text: str) -> Set[str]:
    """Extracts canonical numeric values (e.g. '2,500.00' -> '2500', '1.5x' -> '1.5')."""
    if not text:
        return set()
    normalized = re.sub(r"(?<=\d),(?=\d)", "", text)
    nums: Set[str] = set()
    for raw in _NUMBER_RE.findall(normalized):
        val = raw.rstrip("0").rstrip(".") if "." in raw else raw
        nums.add(val or "0")
    return nums


def _extract_named_entities(claim_text: str) -> Set[str]:
    """Extracts acronyms, CamelCase terms, and mid-sentence capitalized proper entities."""
    if not claim_text:
        return set()
    entities: Set[str] = set()
    for acr in _ACRONYM_ENTITY_RE.findall(claim_text):
        cleaned = acr.strip("-").lower()
        if cleaned and cleaned not in _STOPWORDS and cleaned not in _CURRENCY_ABBREV_WORDS:
            entities.add(cleaned)

    for idx, match in enumerate(_CAPITALIZED_WORD_RE.finditer(claim_text)):
        token = match.group(0).strip("-'")
        lower = token.lower()
        if lower in _STOPWORDS or lower in _CURRENCY_ABBREV_WORDS:
            continue
        is_sentence_start = idx == 0 and match.start() == 0
        if is_sentence_start and not _CAMEL_CASE_RE.match(token) and not token.isupper():
            continue
        entities.add(lower)
    return entities


def _extract_chunk_body(chunk: Dict[str, Any]) -> str:
    """Returns passage body text excluding structural `[Document: ...]` version headers."""
    body = str(chunk.get("text") or "").strip()
    if body:
        return body
    stamped = str(chunk.get("stamped_content") or "").strip()
    return _HEADER_PREFIX_RE.sub("", stamped).strip()


def _claim_spans(answer_text: str) -> List[Tuple[int, int]]:
    """(start, end) offsets of each sentence/bullet claim in the answer, whitespace trimmed."""
    spans: List[Tuple[int, int]] = []
    if not answer_text:
        return spans

    def _add(start: int, end: int) -> None:
        segment = answer_text[start:end]
        stripped = segment.strip()
        if stripped:
            lead = len(segment) - len(segment.lstrip())
            spans.append((start + lead, start + lead + len(stripped)))

    pos = 0
    for raw_line in answer_text.splitlines(keepends=True):
        line_start = pos
        pos += len(raw_line)
        parts = raw_line.splitlines()
        body = parts[0] if parts else ""
        seg_start = 0
        for brk in _SENTENCE_BREAK_RE.finditer(body):
            _add(line_start + seg_start, line_start + brk.start())
            seg_start = brk.end()
        _add(line_start + seg_start, line_start + len(body))
    return spans


def _split_claims(answer_text: str) -> List[str]:
    """Splits assistant answer into sentence/bullet claims."""
    return [answer_text[start:end] for start, end in _claim_spans(answer_text)]


def verify_citations(
    answer_text: str,
    evidence_chunks: List[Dict[str, Any]],
    overlap_threshold: float = 0.35,
) -> CitationVerificationResult:
    """
    Extracts every `[N]` citation anchor from claim sentences and checks:
      1. Token containment >= `overlap_threshold`
      2. Every number in the claim exists in chunk `N`'s passage body text
      3. Every named entity/acronym in the claim exists in chunk `N`
    """
    if not answer_text or not answer_text.strip():
        return CitationVerificationResult(
            total_citations_checked=0,
            supported_count=0,
            unsupported_anchors=[],
            faithfulness_score=1.0,
            is_faithful=True,
        )

    chunks_by_anchor: Dict[int, Dict[str, Any]] = {}
    for idx, chunk in enumerate(evidence_chunks or [], start=1):
        anchor_raw = chunk.get("anchor", idx)
        try:
            anchor_id = int(anchor_raw)
        except (TypeError, ValueError):
            anchor_id = idx
        chunks_by_anchor[anchor_id] = chunk

    total_checked = 0
    supported = 0
    unsupported: List[Dict[str, Any]] = []

    for claim_index, claim in enumerate(_split_claims(answer_text)):
        matches = _CITATION_BRACKET_RE.findall(claim)
        if not matches:
            continue

        claim_clean = _CITATION_BRACKET_RE.sub("", claim).strip()
        claim_tokens = _tokenize_for_grounding(claim_clean)
        claim_numbers = _extract_normalized_numbers(claim_clean)
        claim_entities = _extract_named_entities(claim_clean)

        referenced_anchors: List[int] = []
        for group in matches:
            for num_str in group.split(","):
                num_str = num_str.strip()
                if num_str.isdigit():
                    referenced_anchors.append(int(num_str))

        for anchor in referenced_anchors:
            total_checked += 1
            chunk = chunks_by_anchor.get(anchor)
            if chunk is None:
                unsupported.append({
                    "anchor": anchor,
                    "reason": "out_of_range_anchor",
                    "overlap": 0.0,
                    "claim": claim_clean[:160],
                    "claim_index": claim_index,
                })
                continue

            chunk_body = _extract_chunk_body(chunk)
            chunk_entity_source = " ".join(
                part
                for part in (chunk_body, str(chunk.get("citation") or ""), str(chunk.get("section") or ""))
                if part
            )
            chunk_tokens = _tokenize_for_grounding(chunk_entity_source)
            chunk_numbers = _extract_normalized_numbers(chunk_body)
            chunk_lower = re.sub(r"\s+", " ", chunk_entity_source.lower())

            if not claim_tokens:
                supported += 1
                continue

            containment = len(claim_tokens & chunk_tokens) / len(claim_tokens)
            if containment < overlap_threshold:
                unsupported.append({
                    "anchor": anchor,
                    "reason": "insufficient_evidence_overlap",
                    "overlap": round(containment, 4),
                    "claim": claim_clean[:160],
                    "claim_index": claim_index,
                })
                continue

            missing_numbers = sorted(n for n in claim_numbers if n not in chunk_numbers)
            if missing_numbers:
                unsupported.append({
                    "anchor": anchor,
                    "reason": "ungrounded_numeric_claim",
                    "overlap": round(containment, 4),
                    "missing_numbers": missing_numbers,
                    "claim": claim_clean[:160],
                    "claim_index": claim_index,
                })
                continue

            missing_entities = sorted(
                ent
                for ent in claim_entities
                if not re.search(rf"(?<![a-z0-9]){re.escape(ent)}(?![a-z0-9])", chunk_lower)
            )
            if missing_entities:
                unsupported.append({
                    "anchor": anchor,
                    "reason": "ungrounded_entity_claim",
                    "overlap": round(containment, 4),
                    "missing_entities": missing_entities,
                    "claim": claim_clean[:160],
                    "claim_index": claim_index,
                })
                continue

            supported += 1

    if total_checked == 0:
        return CitationVerificationResult(
            total_citations_checked=0,
            supported_count=0,
            unsupported_anchors=[],
            faithfulness_score=1.0,
            is_faithful=True,
        )

    faithfulness = round(supported / total_checked, 4)
    return CitationVerificationResult(
        total_citations_checked=total_checked,
        supported_count=supported,
        unsupported_anchors=unsupported,
        faithfulness_score=faithfulness,
        is_faithful=(len(unsupported) == 0),
    )


def remove_unsupported_citations(answer_text: str, unsupported_anchors: List[Dict[str, Any]]) -> str:
    """Drops each flagged `[N]` from the claim it was flagged in; every sentence stays as written.

    `unsupported_anchors` comes from `verify_citations` on this same text (it carries
    `claim_index`). Other anchors in a group survive: "[1, 2]" with only 2 flagged becomes "[1]".
    The same anchor cited in a different, supported sentence is left alone.
    """
    if not answer_text or not unsupported_anchors:
        return answer_text

    flagged: Dict[int, Set[int]] = {}
    for item in unsupported_anchors:
        claim_index, anchor = item.get("claim_index"), item.get("anchor")
        if isinstance(claim_index, int) and isinstance(anchor, int):
            flagged.setdefault(claim_index, set()).add(anchor)
    if not flagged:
        return answer_text

    spans = _claim_spans(answer_text)
    result = answer_text
    # Right to left, so earlier offsets stay valid while later claims shrink.
    for claim_index in sorted(flagged, reverse=True):
        if claim_index >= len(spans):
            continue
        start, end = spans[claim_index]
        drop = flagged[claim_index]

        def _replace_group(match: re.Match, drop: Set[int] = drop) -> str:
            nums = [int(n.strip()) for n in match.group(2).split(",") if n.strip().isdigit()]
            kept = [str(n) for n in nums if n not in drop]
            if len(kept) == len(nums):
                return match.group(0)
            return f"{match.group(1)}[{', '.join(kept)}]" if kept else ""

        result = result[:start] + _CITATION_WITH_SPACE_RE.sub(_replace_group, result[start:end]) + result[end:]
    return result


def sanitize_out_of_range_citations(answer_text: str, valid_anchors: Set[int]) -> str:
    """Removes fabricated `[N]` citation tags whose anchor index does not exist in evidence_chunks."""
    if not answer_text or not valid_anchors:
        return answer_text

    def _replace_group(match: re.Match) -> str:
        nums = [int(n.strip()) for n in match.group(1).split(",") if n.strip().isdigit()]
        kept = [str(n) for n in nums if n in valid_anchors]
        return f"[{', '.join(kept)}]" if kept else ""

    cleaned = _CITATION_BRACKET_RE.sub(_replace_group, answer_text)
    return re.sub(r"[ \t]{2,}", " ", cleaned).strip()
