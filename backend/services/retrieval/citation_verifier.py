"""
Citation Entailment Verifier

Verifies post-synthesis that every inline citation anchor `[N]` in the assistant response
references a valid retrieved evidence chunk and is substantiated by lexical/numeric
overlap between the citing claim sentence and chunk `N`'s text.
"""

from dataclasses import dataclass, field
import re
from typing import Any, Dict, List, Optional, Set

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

_CITATION_BRACKET_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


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


def _tokenize_for_entailment(text: str) -> Set[str]:
    """Extracts normalized lowercase content tokens, stripping numeric commas (e.g., 2,500 -> 2500)."""
    if not text:
        return set()
    normalized = re.sub(r"(?<=\d),(?=\d)", "", text.lower())
    raw_tokens = re.findall(r"[a-z0-9]+", normalized)
    return {tok for tok in raw_tokens if len(tok) >= 2 and tok not in _STOPWORDS}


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
    overlap_threshold: float = 0.20,
) -> CitationVerificationResult:
    """
    Extracts every `[N]` citation anchor from claim sentences and checks token-level
    support against `evidence_chunks[anchor == N]`.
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
        claim_tokens = _tokenize_for_entailment(claim_clean)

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

            chunk_source = " ".join(
                str(chunk.get(k) or "")
                for k in ("text", "stamped_content", "citation", "section")
            )
            chunk_tokens = _tokenize_for_entailment(chunk_source)

            if not claim_tokens:
                supported += 1
                continue

            intersection = claim_tokens & chunk_tokens
            containment = len(intersection) / len(claim_tokens)
            union = claim_tokens | chunk_tokens
            jaccard = len(intersection) / len(union) if union else 0.0
            score = max(containment, jaccard)

            if containment >= overlap_threshold or score >= overlap_threshold:
                supported += 1
            else:
                unsupported.append({
                    "anchor": anchor,
                    "reason": "insufficient_evidence_overlap",
                    "overlap": round(containment, 4),
                    "claim": claim_clean[:160],
                })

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
