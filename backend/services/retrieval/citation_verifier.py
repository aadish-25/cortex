"""
Citation Lexical & Factual Grounding Verifier

Verifies post-synthesis that every inline citation anchor `[N]` in the assistant response
references a valid retrieved evidence chunk and is substantiated by lexical overlap plus
numeric and named-entity grounding against chunk `N`'s passage text.
"""

from dataclasses import dataclass, field
import re
from typing import Any, Dict, List, Set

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


def _split_claims(answer_text: str) -> List[str]:
    """Splits assistant answer into sentence/bullet claims."""
    if not answer_text:
        return []
    lines = [line.strip() for line in answer_text.splitlines() if line.strip()]
    claims: List[str] = []
    for line in lines:
        sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\[])", line)
        claims.extend(s.strip() for s in sentences if s.strip())
    return claims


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

    for claim in _split_claims(answer_text):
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
