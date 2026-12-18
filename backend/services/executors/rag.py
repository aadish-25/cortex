"""INTERNAL_RAG: company document search.

Hybrid search (dense + BM25 in parallel), RRF fusion, cross-encoder rerank, evidence gate.
One corrective pass (CRAG) when the first search is FUZZY or LOW. For an "explain in detail"
follow-up the chunks of the earlier answer join the candidates, so the answer can go deeper
instead of falling back.
"""
import asyncio
import time
from typing import Any, List

from backend.models.chat import PlanTask
from backend.services.executors.base import CortexNote, EvidenceBook, ExecutorContext, render_status
from backend.core.config import settings
from backend.core.logging_config import is_test_environment
from backend.services.orchestration.turn_trace import FailureReason
from backend.services.retrieval import semantic_cache
from backend.services.retrieval.crag_service import execute_crag_recovery
from backend.services.retrieval.reranker_service import (
    ConfidenceLevel,
    classify_confidence,
    get_active_reranker_model,
    rerank_chunks,
)
from backend.services.retrieval.retrieval_service import (
    FALLBACK_STRING,
    SearchResult,
    fetch_chunks_by_ids,
    internal_knowledge_search,
)

# An elaborate follow-up gets more room than a fresh question.
ELABORATE_TOP_K = 8


async def run(task: PlanTask, ctx: ExecutorContext) -> tuple[Any, List[str]]:
    seeds: List[dict] = []
    if ctx.seed_chunk_ids:
        try:
            seeds = await fetch_chunks_by_ids(ctx.client, ctx.user, ctx.seed_chunk_ids)
            ctx.trace.ok("rag.seed", f"Reused {len(seeds)} of {len(ctx.seed_chunk_ids)} chunks from the earlier answer")
        except Exception as exc:
            ctx.trace.warn("rag.seed", "Could not load the earlier answer's chunks", error=str(exc))
    top_k = ELABORATE_TOP_K if seeds else ctx.top_k
    scope = ctx.scope
    in_scope = False  # the result below came from the scoped search

    # The cache is for one fresh document question per turn (the orchestrator decides: no
    # follow-up, no seeds). Never under tests or evals, so every measured question runs a real search.
    use_cache = (
        settings.SEMANTIC_CACHE_ENABLED and ctx.cacheable and not seeds and bool(ctx.user_text)
        and not is_test_environment()
    )
    cache_vector = None
    if use_cache:
        cached, cache_vector = await _from_cache(task, ctx, top_k)
        if cached is not None:
            return cached, [c.citation for c in cached.chunks if c.citation]

    try:
        result: SearchResult = await internal_knowledge_search(
            client=ctx.client,
            user=ctx.user,
            query=task.query,
            top_k=top_k,
            extra_candidates=seeds or None,
            scope_doc_ids=scope.doc_ids if scope else None,
        )
        if scope:
            ctx.trace.ok(
                "rag.scope",
                f"Searched {', '.join(scope.titles)[:160]} first",
                reason=scope.reason,
                top_score=round(result.top_score, 3) if result.top_score is not None else None,
                confidence=result.confidence.value,
            )
            in_scope = True
            if result.confidence == ConfidenceLevel.LOW:
                # The conversation's documents have nothing on this: the user moved on. Search all.
                # A FUZZY in-scope answer is kept: a stronger match in another document is usually
                # that document's own version of the topic (the Vault rotation policy for a
                # Northstar question), which is exactly what scoping is for.
                result = await internal_knowledge_search(
                    client=ctx.client,
                    user=ctx.user,
                    query=task.query,
                    top_k=top_k,
                    extra_candidates=seeds or None,
                )
                in_scope = False
                ctx.trace.ok("rag.scope", "Nothing in scope; searched all documents",
                             top_score=round(result.top_score, 3) if result.top_score is not None else None)
    except Exception as exc:
        ctx.trace.error("rag.search", "Document search failed", reason=FailureReason.RETRIEVAL_DOWN, error=str(exc))
        return {"status": "TOOL_ERROR", "reason": FailureReason.RETRIEVAL_DOWN.value,
                "message": "Document search is unavailable right now."}, []

    ctx.trace.ok(
        "rag.search",
        f"Hybrid search for '{task.query[:80]}'",
        dense_hits=result.dense_hits,
        bm25_hits=result.sparse_hits,
        candidates=result.candidates,
        seeded=result.seeded or None,
        top_score=round(result.top_score, 3) if result.top_score is not None else None,
        confidence=result.confidence.value,
        rerank_ms=result.rerank_latency_ms,
    )

    # One corrective pass when the first search is not confident. The part is then settled whatever
    # CRAG returns (looping made unanswerable questions the most expensive ones).
    if result.confidence in (ConfidenceLevel.FUZZY, ConfidenceLevel.LOW):
        initial = result
        crag_t0 = time.perf_counter()
        try:
            recovered = await execute_crag_recovery(
                client=ctx.client,
                session=ctx.session,
                user=ctx.user,
                original_query=task.query,
                top_k=top_k,
                scope_doc_ids=scope.doc_ids if (scope and in_scope) else None,
            )
        except Exception as exc:
            ctx.trace.warn("rag.crag", "Corrective pass failed; keeping the first search", error=str(exc))
            recovered = None

        if recovered is None:
            result = initial
        elif initial.confidence == ConfidenceLevel.FUZZY and initial.chunks and recovered.confidence == ConfidenceLevel.LOW:
            # A failed corrective pass must never throw away usable FUZZY chunks. An "updating
            # policy" note from the probe is kept next to them, never in place of them.
            if recovered.fallback_message and recovered.fallback_message != FALLBACK_STRING:
                initial.notice = recovered.fallback_message
            initial.rerank_latency_ms = round(initial.rerank_latency_ms + recovered.rerank_latency_ms, 2)
            result = initial
        else:
            recovered.rerank_latency_ms = round(initial.rerank_latency_ms + recovered.rerank_latency_ms, 2)
            for name in ("dense_hits", "sparse_hits", "candidates", "seeded"):
                setattr(recovered, name, getattr(initial, name))
            result = recovered
        result.crag_latency_ms = round((time.perf_counter() - crag_t0) * 1000.0, 2)
        result.crag_attempted = True
        if recovered is not None:
            ctx.trace.ok(
                "rag.crag",
                "Corrective pass ran",
                before=initial.confidence.value,
                after=recovered.confidence.value,
                kept="first search" if result is initial else "corrective search",
                crag_ms=result.crag_latency_ms,
            )

    if result.confidence == ConfidenceLevel.LOW and not result.chunks:
        ctx.trace.warn(
            "rag.gate",
            "No chunk scored high enough to use",
            reason=FailureReason.NO_MATCH,
            top_score=round(result.top_score, 3) if result.top_score is not None else None,
        )

    if use_cache and result.confidence == ConfidenceLevel.HIGH and result.chunks:
        try:
            ids = [c.chunk_id for c in result.chunks]
            doc_ids = sorted({str(c.payload.get("document_id") or "") for c in result.chunks} - {""})
            await asyncio.to_thread(
                semantic_cache.store, ctx.client, ctx.user, ctx.user_text, _scope_key(ctx), ids, doc_ids, cache_vector
            )
        except Exception as exc:
            ctx.trace.warn("rag.cache", "Could not save this search to the cache", error=str(exc))

    citations = [c.citation for c in result.chunks if c.citation]
    return result, citations


async def _from_cache(task: PlanTask, ctx: ExecutorContext, top_k: int):
    """A cached hit is served only if its chunks still pass RBAC and still rerank HIGH."""
    t0 = time.perf_counter()
    try:
        hit = await asyncio.to_thread(semantic_cache.lookup, ctx.client, ctx.user, ctx.user_text, _scope_key(ctx))
    except Exception as exc:
        ctx.trace.warn("rag.cache", "Cache lookup failed; searching normally", error=str(exc))
        return None, None
    if not hit.chunk_ids:
        ctx.trace.ok("rag.cache", "Cache miss",
                     nearest=round(hit.similarity, 3) if hit.similarity is not None else None)
        return None, hit.vector

    candidates = await fetch_chunks_by_ids(ctx.client, ctx.user, hit.chunk_ids)
    if not candidates:
        ctx.trace.ok("rag.cache", "Cache hit had no chunks this user can still read; searching normally")
        return None, hit.vector
    reranked = await asyncio.to_thread(rerank_chunks, task.query, candidates, top_k=top_k)
    model = get_active_reranker_model()
    top = float(reranked[0].score) if reranked else 0.0
    if classify_confidence(top, model_id=model) != ConfidenceLevel.HIGH:
        ctx.trace.ok("rag.cache", "Cache hit failed the rerank check; searching normally", top_score=round(top, 3))
        return None, hit.vector

    elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
    ctx.trace.ok("rag.cache", "Served from the cache (exact match)" if hit.exact else "Served from the cache (similar question)",
                 similarity=round(hit.similarity or 0, 3),
                 chunks=len(reranked), top_score=round(top, 3), cache_ms=elapsed)
    return SearchResult(
        query=task.query,
        confidence=ConfidenceLevel.HIGH,
        chunks=reranked,
        top_score=top,
        reranker_scores=[float(c.score) for c in reranked],
        rerank_latency_ms=elapsed,
        reranker_model=model,
        cache_hit=True,
    ), hit.vector


def _scope_key(ctx: ExecutorContext) -> str:
    return ctx.scope.key if ctx.scope else ""


def render(output: Any, book: EvidenceBook) -> str:
    if not isinstance(output, SearchResult):
        return render_status(output) or ""
    if not output.chunks:
        return CortexNote(output.fallback_message) if output.fallback_message else ""
    blocks: List[str] = []
    first_anchor = len(book.citation_map) + 1
    for chunk in output.chunks:
        chunk_id = getattr(chunk, "chunk_id", "")
        if book.has_chunk(chunk_id):
            continue  # another part of this turn already showed this chunk
        anchor = book.add(
            citation=chunk.citation,
            text=chunk.text,
            chunk_id=chunk_id,
            section=getattr(chunk, "section", ""),
            department=getattr(chunk, "department", ""),
            score=round(float(chunk.score), 4),
            document_id=str((getattr(chunk, "payload", None) or {}).get("document_id") or ""),
        )
        section = getattr(chunk, "section", "") or ""
        # The heading path tells the model which branch of the document this
        # came from (e.g. "Leave > Contractors" vs "Leave > Employees").
        where = f" (Section: {section})" if section and not section.startswith("Page ") else ""
        blocks.append(f"[{anchor}] [{chunk.citation}]{where}\n{chunk.text}")
    if output.notice:
        book.note(f"Document Search Note: {output.notice}")
    if not blocks:
        return ""
    index = "\n".join(f"[{n}] {c}" for n, c in book.citation_map.items() if n >= first_anchor)
    return "\n\n".join(blocks) + f"\n\nCitation Map:\n{index}"
