"""RAG executor: FUZZY chunks survive a failed corrective pass; LOW gives the fixed reply."""
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.models.chat import PlanTask, PlanTaskType
from backend.services.executors import rag
from backend.services.executors.base import EvidenceBook, ExecutorContext
from backend.services.orchestration.turn_trace import TurnTrace
from backend.services.retrieval.reranker_service import ConfidenceLevel, ScoredChunk
from backend.services.retrieval.retrieval_service import FALLBACK_STRING, SearchResult


def _ctx():
    return ExecutorContext(client=MagicMock(), session=AsyncMock(), user=MagicMock(), trace=TurnTrace())


def _chunk():
    return ScoredChunk(chunk_id="c1", text="Contractors get 10 days.", citation="[Leave Policy]",
                       section="Contractors", department="HR", clearance_level="Internal", score=0.4, payload={})


@pytest.mark.asyncio
async def test_fuzzy_chunks_are_kept_when_crag_comes_back_low():
    fuzzy = SearchResult(query="q", confidence=ConfidenceLevel.FUZZY, chunks=[_chunk()], top_score=0.4)
    low = SearchResult(query="q", confidence=ConfidenceLevel.LOW, chunks=[], fallback_message=FALLBACK_STRING)
    with patch.object(rag, "internal_knowledge_search", new=AsyncMock(return_value=fuzzy)), \
         patch.object(rag, "execute_crag_recovery", new=AsyncMock(return_value=low)):
        out, _ = await rag.run(PlanTask(id=1, type=PlanTaskType.INTERNAL_RAG, query="q"), _ctx())
    assert out.chunks and out.fallback_message is None
    text = rag.render(out, EvidenceBook())
    assert "Contractors get 10 days." in text and FALLBACK_STRING not in text


@pytest.mark.asyncio
async def test_updating_notice_is_shown_next_to_chunks_not_instead():
    fuzzy = SearchResult(query="q", confidence=ConfidenceLevel.FUZZY, chunks=[_chunk()], top_score=0.4)
    probe = SearchResult(query="q", confidence=ConfidenceLevel.LOW, chunks=[], fallback_message="This policy is being updated.")
    with patch.object(rag, "internal_knowledge_search", new=AsyncMock(return_value=fuzzy)), \
         patch.object(rag, "execute_crag_recovery", new=AsyncMock(return_value=probe)):
        out, _ = await rag.run(PlanTask(id=1, type=PlanTaskType.INTERNAL_RAG, query="q"), _ctx())
    book = EvidenceBook()
    text = rag.render(out, book)
    # The chunk stays evidence; the probe's notice is Cortex's own note, kept apart from it.
    assert "Contractors get 10 days." in text and "being updated" not in text
    assert any("being updated" in n for n in book.notes)


@pytest.mark.asyncio
async def test_search_failure_is_a_typed_error_in_the_trace():
    ctx = _ctx()
    with patch.object(rag, "internal_knowledge_search", new=AsyncMock(side_effect=RuntimeError("qdrant down"))):
        out, _ = await rag.run(PlanTask(id=1, type=PlanTaskType.INTERNAL_RAG, query="q"), ctx)
    assert out["reason"] == "RETRIEVAL_DOWN"
    assert ctx.trace.to_payload()["errors"] == 1
