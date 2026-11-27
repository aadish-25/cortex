from dataclasses import dataclass
from enum import Enum
import logging
from typing import List, Dict, Any, Optional

from fastembed.rerank.cross_encoder import TextCrossEncoder

from backend.core.config import settings

logger = logging.getLogger(__name__)

_reranker_instance: Optional[TextCrossEncoder] = None


class ConfidenceLevel(str, Enum):
    HIGH = "HIGH"
    FUZZY = "FUZZY"
    LOW = "LOW"


@dataclass
class ScoredChunk:
    chunk_id: str
    text: str
    citation: str
    section: str
    department: str
    clearance_level: str
    score: float
    payload: Dict[str, Any]


def _sigmoid(x: float) -> float:
    """Maps raw cross-encoder logit scores (unbounded) to [0, 1] probability."""
    import math
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def classify_confidence(top_score: float) -> ConfidenceLevel:
    """
    Classifies sigmoid-calibrated [0, 1] top reranker score into deterministic confidence tiers:
      - HIGH >= 0.70 (positive logit >= +0.85)
      - FUZZY in [0.40, 0.70) (triggers single-pass CRAG recovery)
      - LOW < 0.40 (rejects with fallback or updating probe)
    """
    if top_score >= settings.RERANKER_CONFIDENCE_THRESHOLD:
        return ConfidenceLevel.HIGH
    elif top_score >= settings.RERANKER_FUZZY_THRESHOLD:
        return ConfidenceLevel.FUZZY
    return ConfidenceLevel.LOW


def get_reranker() -> TextCrossEncoder:
    """
    Lazy-loaded singleton instance of FastEmbed Cross-Encoder.
    Uses configured multilingual cross-encoder (Hinglish + multi-script support)
    when locally cached, falling back immediately to already-cached local MiniLM
    to avoid blocking live request paths on 1GB+ downloads.
    """
    global _reranker_instance

    if _reranker_instance is None:
        primary_model = settings.RERANKER_MODEL
        fallback_model = "Xenova/ms-marco-MiniLM-L-6-v2"
        # 1. Prefer already-cached primary multilingual model (non-blocking)
        try:
            _reranker_instance = TextCrossEncoder(model_name=primary_model, local_files_only=True)
            return _reranker_instance
        except Exception:
            pass

        # 2. Use already-cached MiniLM immediately instead of blocking live HTTP turns on 1.1GB download
        if primary_model != fallback_model:
            try:
                _reranker_instance = TextCrossEncoder(model_name=fallback_model, local_files_only=True)
                logger.warning(
                    "Primary reranker '%s' is not cached locally yet; using cached '%s' to avoid blocking live requests.",
                    primary_model,
                    fallback_model,
                )
                return _reranker_instance
            except Exception:
                pass

        # 3. Cold machine with neither model cached: download primary, then fallback
        try:
            _reranker_instance = TextCrossEncoder(model_name=primary_model)
        except Exception as exc:
            logger.warning(
                "Could not load primary reranker '%s' (%s); falling back to %s",
                primary_model,
                exc,
                fallback_model,
            )
            _reranker_instance = TextCrossEncoder(model_name=fallback_model)
    return _reranker_instance


def rerank_chunks(
    query: str,
    candidates: List[Dict[str, Any]],
    top_k: int = 5,
) -> List[ScoredChunk]:
    """
    Evaluates (query, candidate_text) pairs with deep cross-attention.
    Eliminates bi-encoder semantic drift and returns top_k sorted passages.
    """
    if not candidates:
        return []

    reranker = get_reranker()

    # Prefer stamped_content (D6 Identity Header) if present for contextual grounding
    passages = [c.get("stamped_content") or c.get("text", "") for c in candidates]

    # Generate cross-encoder raw logits and sigmoid-normalize to [0, 1] probabilities
    raw_scores = list(reranker.rerank(query, passages))

    scored_list: List[ScoredChunk] = []
    for candidate, score in zip(candidates, raw_scores):
        scored_list.append(
            ScoredChunk(
                chunk_id=str(candidate.get("id", "")),
                text=candidate.get("text", ""),
                citation=candidate.get("citation", ""),
                section=candidate.get("section", ""),
                department=candidate.get("department", ""),
                clearance_level=candidate.get("clearance_level", ""),
                score=_sigmoid(float(score)),
                payload=candidate,
            )
        )

    # Sort descending by neural score
    scored_list.sort(key=lambda x: x.score, reverse=True)
    return scored_list[:top_k]
