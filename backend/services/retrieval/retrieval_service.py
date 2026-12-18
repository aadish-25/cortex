import asyncio
from dataclasses import dataclass, field
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from qdrant_client import QdrantClient, models

from backend.services.retrieval.access_filter import build_document_access_filter
from backend.core.config import settings
from backend.models.user import User
from backend.services.retrieval.reranker_service import (
    ConfidenceLevel,
    ScoredChunk,
    classify_confidence,
    get_active_reranker_model,
    rerank_chunks,
)
from backend.services.vector.vector_service import (
    generate_dense_embeddings,
    generate_sparse_embeddings,
    generate_sparse_query_embeddings,
)

# The one "nothing found" sentence; chat_service and CRAG reuse it.
FALLBACK_STRING = (
    "I couldn't find verified information in the documents you have access to."
)

_STAMPED_DOC_HEADER_RE = re.compile(
    r"^\[Document:\s*(.+?)\s*\|\s*Version:\s*\d+\s*\|\s*Department:\s*(.+?)\s*\|"
)


def _extract_hit_version_info(hit: Any) -> Tuple[str, str, int]:
    """Extracts (document_id, logical_doc_key, version) from a Qdrant ScoredPoint payload."""
    payload = getattr(hit, "payload", None) or {}
    doc_id = str(payload.get("document_id") or payload.get("doc_id") or "").strip()
    try:
        version = int(payload.get("version") or 1)
    except (TypeError, ValueError):
        version = 1

    logical_key = ""
    stamped = str(payload.get("stamped_content") or "")
    header_match = _STAMPED_DOC_HEADER_RE.match(stamped)
    if header_match:
        title_part = header_match.group(1).strip().lower()
        dept_part = header_match.group(2).strip().lower()
        logical_key = f"{dept_part}::{title_part}"

    return doc_id, logical_key, version


def deduplicate_hits_by_highest_version(
    dense_hits: List[Any],
    sparse_hits: List[Any],
) -> Tuple[List[Any], List[Any]]:
    """
    Filters out superseded document-version hits across both modalities so a lag or
    non-atomic failure in Qdrant deletion never leaks stale chunks alongside newer ones.
    """
    max_by_doc_id: Dict[str, int] = {}
    max_by_logical: Dict[str, int] = {}

    for hit in (*dense_hits, *sparse_hits):
        doc_id, logical_key, version = _extract_hit_version_info(hit)
        if doc_id and version > max_by_doc_id.get(doc_id, 0):
            max_by_doc_id[doc_id] = version
        if logical_key and version > max_by_logical.get(logical_key, 0):
            max_by_logical[logical_key] = version

    def _keep(hit: Any) -> bool:
        doc_id, logical_key, version = _extract_hit_version_info(hit)
        if doc_id and version < max_by_doc_id.get(doc_id, version):
            return False
        if logical_key and version < max_by_logical.get(logical_key, version):
            return False
        return True

    return [h for h in dense_hits if _keep(h)], [h for h in sparse_hits if _keep(h)]


@dataclass
class SearchResult:
    query: str
    confidence: ConfidenceLevel
    chunks: List[ScoredChunk]
    fallback_message: Optional[str] = None
    top_score: Optional[float] = None
    reranker_scores: List[float] = field(default_factory=list)
    rerank_latency_ms: float = 0.0
    crag_latency_ms: float = 0.0
    reranker_model: Optional[str] = None
    # Set by the RAG executor once the single corrective (CRAG) pass has run for this task.
    crag_attempted: bool = False
    # A note shown next to the chunks (e.g. "this policy is being updated"), never instead of them.
    notice: Optional[str] = None
    # Debug counts for the turn trace.
    dense_hits: int = 0
    sparse_hits: int = 0
    candidates: int = 0
    seeded: int = 0
    # Served from the semantic cache (chunks re-fetched with RBAC and re-ranked).
    cache_hit: bool = False


def build_3d_rbac_filter(user: User) -> models.Filter:
    """
    Qdrant filter that makes unauthorized chunks unreachable (D3): live versions only, clearance
    at or below the user's, and own department or PUBLIC. The rule lives in access_filter.
    """
    return build_document_access_filter(user, is_live=True)


async def execute_hybrid_search(
    client: QdrantClient,
    query: str,
    rbac_filter: models.Filter,
    dense_limit: int = settings.DENSE_TOP_K,
    sparse_limit: int = settings.SPARSE_TOP_K,
) -> Tuple[List[Any], List[Any]]:
    """
    Generates query vectors and executes Dense + Sparse BM25 searches in parallel via asyncio.gather.
    Uses modern Qdrant client.query_points with named vector targets ('dense' and 'bm25').
    """
    # 1. Embed query into Dense 384d float vector and Sparse BM25 token vector in parallel off the event loop
    dense_vecs, sparse_vecs = await asyncio.gather(
        asyncio.to_thread(generate_dense_embeddings, [query]),
        asyncio.to_thread(generate_sparse_query_embeddings, [query]),
    )
    query_dense = dense_vecs[0]
    query_sparse = sparse_vecs[0]

    loop = asyncio.get_running_loop()

    # 2. Dispatch Dense semantic search in thread pool
    dense_task = loop.run_in_executor(
        None,
        lambda: client.query_points(
            collection_name=settings.QDRANT_COLLECTION,
            query=query_dense,
            using="dense",
            query_filter=rbac_filter,
            limit=dense_limit,
        ).points,
    )

    # 3. Dispatch Sparse BM25 lexical search in thread pool
    sparse_task = loop.run_in_executor(
        None,
        lambda: client.query_points(
            collection_name=settings.QDRANT_COLLECTION,
            query=query_sparse,
            using="bm25",
            query_filter=rbac_filter,
            limit=sparse_limit,
        ).points,
    )

    dense_hits, sparse_hits = await asyncio.gather(dense_task, sparse_task)
    return dense_hits, sparse_hits


def reciprocal_rank_fusion(
    dense_hits: List[Any],
    sparse_hits: List[Any],
    k: int = settings.RRF_K,
    top_k: int = 25,
    alpha: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """
    Fuses dense and sparse result lists using Weighted Reciprocal Rank Fusion (RRF).
    Formula: score(d) = alpha * (1 / (k + rank_dense(d) + 1))
                      + (1 - alpha) * (1 / (k + rank_sparse(d) + 1)).
    Deduplicates superseded document versions (keeping highest version) before ranking.
    """
    dense_hits, sparse_hits = deduplicate_hits_by_highest_version(dense_hits, sparse_hits)

    weight = settings.RETRIEVAL_ALPHA if alpha is None else max(0.0, min(1.0, float(alpha)))
    dense_weight = weight
    sparse_weight = 1.0 - weight

    rrf_scores: Dict[str, float] = {}
    hit_data: Dict[str, Dict[str, Any]] = {}

    # Accumulate weighted reciprocal rank scores from dense search
    if dense_weight > 0.0:
        for rank, hit in enumerate(dense_hits):
            doc_id = str(hit.id)
            payload = dict(hit.payload or {})
            payload["id"] = doc_id
            hit_data[doc_id] = payload
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + dense_weight * (1.0 / (k + rank + 1))

    # Accumulate weighted reciprocal rank scores from sparse BM25 search
    if sparse_weight > 0.0:
        for rank, hit in enumerate(sparse_hits):
            doc_id = str(hit.id)
            if doc_id not in hit_data:
                payload = dict(hit.payload or {})
                payload["id"] = doc_id
                hit_data[doc_id] = payload
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + sparse_weight * (1.0 / (k + rank + 1))

    # Sort candidates descending by fused weighted RRF score
    sorted_ids = sorted(
        rrf_scores.keys(), key=lambda doc_id: rrf_scores[doc_id], reverse=True
    )
    return [hit_data[doc_id] for doc_id in sorted_ids[:top_k]]


async def internal_knowledge_search(
    client: QdrantClient,
    user: User,
    query: str,
    top_k: int = 5,
    alpha: Optional[float] = None,
    rrf_top_k: int = settings.RRF_TOP_K,
    extra_candidates: Optional[List[Dict[str, Any]]] = None,
    scope_doc_ids: Optional[List[str]] = None,
) -> SearchResult:
    """
    End-to-End Enterprise Retrieval Pipeline (Phase 2.5):
    1. Zero-Knowledge 3D RBAC Pre-Filter (Decision D3).
    2. Parallel Dense + BM25 Qdrant Search (asyncio.gather).
    3. Weighted Reciprocal Rank Fusion (RRF) -> Top candidates.
    4. FastEmbed Cross-Encoder Re-Ranking -> Top 5 passages (Decision D7).
    5. Calibrated Confidence Cutoff (Decisions D10 & D11).
    """
    # 1. Build RBAC pre-filter (unauthorized vectors are unreachable), narrowed to the
    #    conversation's documents when a scope is given (see doc_scope).
    rbac_filter = build_3d_rbac_filter(user)
    if scope_doc_ids:
        rbac_filter = models.Filter(must=[
            rbac_filter,
            models.FieldCondition(key="document_id", match=models.MatchAny(any=list(scope_doc_ids))),
        ])

    # 2. Execute parallel hybrid retrieval
    dense_hits, sparse_hits = await execute_hybrid_search(client, query, rbac_filter)

    # 3. Fuse candidates via Weighted Reciprocal Rank Fusion (RRF)
    candidates = reciprocal_rank_fusion(
        dense_hits,
        sparse_hits,
        top_k=rrf_top_k,
        alpha=alpha,
    )
    # Chunks an earlier answer was built from ("explain in detail") compete in the same rerank.
    seeded = 0
    if extra_candidates:
        known = {str(c.get("id")) for c in candidates}
        for extra in extra_candidates:
            if str(extra.get("id")) not in known:
                candidates.append(extra)
                known.add(str(extra.get("id")))
                seeded += 1
    counts = {
        "dense_hits": len(dense_hits),
        "sparse_hits": len(sparse_hits),
        "candidates": len(candidates),
        "seeded": seeded,
    }
    if not candidates:
        return SearchResult(
            query=query,
            confidence=ConfidenceLevel.LOW,
            chunks=[],
            fallback_message=FALLBACK_STRING,
            **counts,
        )

    # 4. Neural Cross-Encoder Re-ranking off the event loop
    rerank_t0 = time.perf_counter()
    reranked = await asyncio.to_thread(rerank_chunks, query, candidates, top_k=top_k)
    rerank_latency_ms = round((time.perf_counter() - rerank_t0) * 1000.0, 2)
    active_reranker = get_active_reranker_model()
    scores = [float(c.score) for c in reranked]
    top_score = scores[0] if scores else 0.0
    confidence = classify_confidence(top_score, model_id=active_reranker)

    # 5. Low confidence cutoff (reject with uniform fallback string, 0 tokens to LLM)
    if confidence == ConfidenceLevel.LOW:
        return SearchResult(
            query=query,
            confidence=confidence,
            chunks=[],
            fallback_message=FALLBACK_STRING,
            top_score=top_score if scores else None,
            reranker_scores=scores,
            rerank_latency_ms=rerank_latency_ms,
            reranker_model=active_reranker,
            **counts,
        )

    return SearchResult(
        query=query,
        confidence=confidence,
        chunks=reranked,
        fallback_message=None,
        top_score=top_score if scores else None,
        reranker_scores=scores,
        rerank_latency_ms=rerank_latency_ms,
        reranker_model=active_reranker,
        **counts,
    )


async def fetch_chunks_by_ids(client: QdrantClient, user: User, chunk_ids: List[str]) -> List[Dict[str, Any]]:
    """Loads earlier chunks by id, as rerank candidates. The user's RBAC filter is applied again,
    so a chunk the user can no longer see (or a superseded version) simply does not come back."""
    ids = [str(i) for i in chunk_ids if i][:20]
    if not ids:
        return []
    id_and_access = models.Filter(must=[models.HasIdCondition(has_id=ids), build_3d_rbac_filter(user)])
    points, _ = await asyncio.to_thread(
        lambda: client.scroll(
            collection_name=settings.QDRANT_COLLECTION,
            scroll_filter=id_and_access,
            limit=len(ids),
            with_payload=True,
            with_vectors=False,
        )
    )
    out: List[Dict[str, Any]] = []
    for p in points:
        payload = dict(p.payload or {})
        payload["id"] = str(p.id)
        out.append(payload)
    return out
