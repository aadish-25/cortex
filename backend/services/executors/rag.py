"""INTERNAL_RAG: company document search.

Hybrid search (dense + BM25 in parallel), RRF fusion, cross-encoder rerank, evidence gate.
One corrective pass (CRAG) when the first search is FUZZY or LOW. For an "explain in detail"
follow-up the chunks of the earlier answer join the candidates, so the answer can go deeper
instead of falling back.
"""
import time
from typing import Any, List

from backend.models.chat import PlanTask
from backend.services.executors.base import EvidenceBook, ExecutorContext, render_status
from backend.services.orchestration.turn_trace import FailureReason
from backend.services.retrieval.crag_service import execute_crag_recovery
from backend.services.retrieval.reranker_service import ConfidenceLevel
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

    try:
        result: SearchResult = await internal_knowledge_search(
            client=ctx.client,
            user=ctx.user,
            query=task.query,
            top_k=top_k,
            extra_candidates=seeds or None,
        )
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
        cut_by_relative_score=result.cut_by_relative_score or None,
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

    citations = [c.citation for c in result.chunks if c.citation]
    return result, citations


def render(output: Any, book: EvidenceBook) -> str:
    if not isinstance(output, SearchResult):
        return render_status(output) or ""
    if not output.chunks:
        return output.fallback_message or ""
    blocks: List[str] = []
    first_anchor = len(book.citation_map) + 1
    for chunk in output.chunks:
        anchor = book.add(
            citation=chunk.citation,
            text=chunk.text,
            chunk_id=getattr(chunk, "chunk_id", ""),
            section=getattr(chunk, "section", ""),
            department=getattr(chunk, "department", ""),
            score=round(float(chunk.score), 4),
        )
        section = getattr(chunk, "section", "") or ""
        # The heading path tells the model which branch of the document this
        # came from (e.g. "Leave > Contractors" vs "Leave > Employees").
        where = f" (Section: {section})" if section and not section.startswith("Page ") else ""
        blocks.append(f"[{anchor}] [{chunk.citation}]{where}\n{chunk.text}")
    index = "\n".join(f"[{n}] {c}" for n, c in book.citation_map.items() if n >= first_anchor)
    text = "\n\n".join(blocks) + f"\n\nCitation Map:\n{index}"
    if output.notice:
        text += f"\n\nNote: {output.notice}"
    return text
