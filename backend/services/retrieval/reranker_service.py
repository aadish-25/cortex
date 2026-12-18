from dataclasses import dataclass
from enum import Enum
import logging
import os
from typing import Any, Dict, List, Optional, Tuple

from fastembed.rerank.cross_encoder import TextCrossEncoder

from backend.core.config import settings

logger = logging.getLogger(__name__)

DEFAULT_MINILM_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
# ONNX threads: half the logical cores, at most 4, with spin-waiting off so parallel tasks don't
# fight for the CPU. Unthrottled on a 16-thread Windows laptop, 8 threads were ~100 ms faster per
# rerank; under Windows power throttling (see core/process_priority) 4 threads took a median
# 6.8 s against 17.9 s for 8, so the smaller pool is the safer default.
_DEFAULT_ONNX_THREADS: int = max(2, min(4, (os.cpu_count() or 4) // 2))
# Small batches pad each (query, passage) pair to a shorter length. Same scores (checked: max
# difference 0.0), and 8 threads at batch 4 took 309 ms instead of 500 ms at batch 64.
RERANK_BATCH_SIZE: int = 4
_DEFAULT_ORT_SESSION_OPTIONS: Dict[str, str] = {"session.intra_op.allow_spinning": "0"}

_reranker_instance: Optional[TextCrossEncoder] = None
_active_reranker_model: Optional[str] = None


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


def get_active_reranker_model() -> str:
    """Returns the identifier of the cross-encoder model currently backing rerank calls."""
    return _active_reranker_model or settings.RERANKER_MODEL


def get_confidence_thresholds(model_id: Optional[str] = None) -> Tuple[float, float]:
    """
    Returns (high_threshold, fuzzy_threshold). Both come from settings only (calibrated for the
    default MiniLM reranker); change RERANKER_*_THRESHOLD there when switching models.
    """
    return (settings.RERANKER_CONFIDENCE_THRESHOLD, settings.RERANKER_FUZZY_THRESHOLD)


def classify_confidence(top_score: float, model_id: Optional[str] = None) -> ConfidenceLevel:
    """
    Classifies sigmoid-calibrated [0, 1] top reranker score into deterministic confidence tiers
    using thresholds calibrated for the active reranker model ID.
    """
    high_threshold, fuzzy_threshold = get_confidence_thresholds(model_id)
    if top_score >= high_threshold:
        return ConfidenceLevel.HIGH
    elif top_score >= fuzzy_threshold:
        return ConfidenceLevel.FUZZY
    return ConfidenceLevel.LOW


def get_reranker() -> TextCrossEncoder:
    """
    Lazy-loaded singleton instance of FastEmbed Cross-Encoder.
    Uses configured primary model when locally cached, falling back with a loud
    alert and model-specific threshold adjustment to cached MiniLM when needed.
    """
    global _reranker_instance, _active_reranker_model

    if _reranker_instance is None:
        primary_model = settings.RERANKER_MODEL
        fallback_model = DEFAULT_MINILM_MODEL
        # 1. Prefer already-cached primary model (non-blocking)
        try:
            _reranker_instance = TextCrossEncoder(
                model_name=primary_model,
                local_files_only=True,
                threads=_DEFAULT_ONNX_THREADS,
                extra_session_options=_DEFAULT_ORT_SESSION_OPTIONS,
            )
            _active_reranker_model = primary_model
            return _reranker_instance
        except Exception:
            pass

        # 2. Fallback to already-cached lightweight English MiniLM cleanly with loud alert
        if primary_model != fallback_model:
            try:
                _reranker_instance = TextCrossEncoder(
                    model_name=fallback_model,
                    local_files_only=True,
                    threads=_DEFAULT_ONNX_THREADS,
                    extra_session_options=_DEFAULT_ORT_SESSION_OPTIONS,
                )
                _active_reranker_model = fallback_model
                fb_high, fb_fuzzy = get_confidence_thresholds(fallback_model)
                logger.error(
                    "ALERT: Primary reranker '%s' is not cached locally; falling back to '%s' "
                    "and switching confidence cutoffs to HIGH>=%.2f, FUZZY>=%.2f.",
                    primary_model,
                    fallback_model,
                    fb_high,
                    fb_fuzzy,
                )
                return _reranker_instance
            except Exception:
                pass

        # 3. Cold machine with neither model cached: download primary, then fallback
        try:
            _reranker_instance = TextCrossEncoder(
                model_name=primary_model,
                threads=_DEFAULT_ONNX_THREADS,
                extra_session_options=_DEFAULT_ORT_SESSION_OPTIONS,
            )
            _active_reranker_model = primary_model
        except Exception as exc:
            fb_high, fb_fuzzy = get_confidence_thresholds(fallback_model)
            logger.error(
                "ALERT: Could not load primary reranker '%s' (%s); falling back to '%s' "
                "(thresholds HIGH>=%.2f, FUZZY>=%.2f).",
                primary_model,
                exc,
                fallback_model,
                fb_high,
                fb_fuzzy,
            )
            _reranker_instance = TextCrossEncoder(
                model_name=fallback_model,
                threads=_DEFAULT_ONNX_THREADS,
                extra_session_options=_DEFAULT_ORT_SESSION_OPTIONS,
            )
            _active_reranker_model = fallback_model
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
    raw_scores = list(reranker.rerank(query, passages, batch_size=RERANK_BATCH_SIZE))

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
    # Only the best chunk decides the confidence tier; every other chunk must clear the FUZZY bar on
    # its own, or a 0.02 chunk rides along with a 0.99 one into the answer and its sources.
    # The best chunk is always returned so callers can still read the top score.
    floor = settings.RERANKER_FUZZY_THRESHOLD
    kept = scored_list[:1] + [c for c in scored_list[1:] if c.score >= floor]
    return kept[:top_k]


def warmup_reranker() -> None:
    """Preloads cross-encoder ONNX weights and pre-allocates batch inference buffers at boot."""
    reranker = get_reranker()
    sample_passage = (
        "[Document: Corporate Policy | Department: Enterprise | Section: Guidelines] "
        "Authorized personnel receive per-diem allowances and expense reimbursements subject to audit verification. "
        * 4
    )
    list(reranker.rerank("policy allowance guidelines for personnel", [sample_passage] * 12))
