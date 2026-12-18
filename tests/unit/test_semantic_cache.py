"""Semantic retrieval cache: access groups, threshold, and the RAG executor's hit check."""
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.models.enums import Role
from backend.services.executors import rag
from backend.services.executors.base import ExecutorContext
from backend.services.orchestration.turn_trace import TurnTrace
from backend.services.retrieval import semantic_cache
from backend.services.retrieval.reranker_service import ConfidenceLevel, ScoredChunk


def _user(role=Role.EMPLOYEE, department="HR", clearance="INTERNAL"):
    return SimpleNamespace(role=role, department=department, clearance_level=clearance)


def test_access_group_separates_departments_and_clearance():
    assert semantic_cache.access_group(_user(role=Role.ADMIN)) == "admin"
    assert semantic_cache.access_group(_user()) == "HR|INTERNAL"
    assert semantic_cache.access_group(_user(department="ENG")) != semantic_cache.access_group(_user())
    assert semantic_cache.access_group(_user(clearance="PUBLIC")) != semantic_cache.access_group(_user())


def _client_with(score, chunk_ids):
    client = MagicMock()
    client.collection_exists.return_value = True
    client.retrieve.return_value = []  # no exact match
    point = SimpleNamespace(score=score, payload={"chunk_ids": chunk_ids})
    client.query_points.return_value = SimpleNamespace(points=[point])
    return client


def test_lookup_below_threshold_is_a_miss():
    with patch.object(semantic_cache, "_embed", return_value=[0.1] * 384):
        hit = semantic_cache.lookup(_client_with(0.90, ["a"]), _user(), "notice period for contractors")
    assert hit.chunk_ids == []
    assert hit.similarity == pytest.approx(0.90)
    assert hit.vector is not None


def test_lookup_hit_filters_by_access_group():
    client = _client_with(0.99, ["a", "b"])
    with patch.object(semantic_cache, "_embed", return_value=[0.1] * 384):
        hit = semantic_cache.lookup(client, _user(), "notice period for contractors")
    assert hit.chunk_ids == ["a", "b"]
    query_filter = client.query_points.call_args.kwargs["query_filter"]
    assert any(getattr(c, "key", None) == "access_group" and c.match.value == "HR|INTERNAL" for c in query_filter.must)


def test_store_overwrites_the_same_query():
    client = MagicMock()
    client.collection_exists.return_value = True
    with patch.object(semantic_cache, "_embed", return_value=[0.1] * 384):
        semantic_cache.store(client, _user(), "Notice  period?", ["a"], ["d1"])
        semantic_cache.store(client, _user(), "notice period", ["b"], ["d1"])
    first = client.upsert.call_args_list[0].kwargs["points"][0].id
    second = client.upsert.call_args_list[1].kwargs["points"][0].id
    assert first == second


def test_similarity_threshold_is_strict():
    assert semantic_cache.settings.SEMANTIC_CACHE_THRESHOLD >= 0.98
    with patch.object(semantic_cache, "_embed", return_value=[0.1] * 384):
        # 0.966 is where an extra "and how do I claim it" scored; it must miss
        miss = semantic_cache.lookup(_client_with(0.966, ["a"]), _user(), "q")
        hit = semantic_cache.lookup(_client_with(0.987, ["a"]), _user(), "q")
    assert miss.chunk_ids == [] and hit.chunk_ids == ["a"]


def test_removing_documents_clears_only_entries_that_used_them():
    client = MagicMock()
    client.collection_exists.return_value = True
    semantic_cache.invalidate_query_cache(client, ["d1"])
    client.delete_collection.assert_not_called()
    cond = client.delete.call_args.kwargs["points_selector"].filter.must[0]
    assert cond.key == "doc_ids" and cond.match.any == ["d1"]
    semantic_cache.invalidate_query_cache(client)
    client.delete_collection.assert_called_once()


def _scored(score):
    return ScoredChunk(chunk_id="a", text="t", citation="[Doc, p. 1]", section="Leave",
                       department="HR", clearance_level="INTERNAL", score=score, payload={})


def _ctx():
    return ExecutorContext(client=MagicMock(), session=AsyncMock(), user=_user(), trace=TurnTrace(), cacheable=True)


@pytest.mark.asyncio
async def test_cache_hit_served_only_when_rerank_is_high():
    task = SimpleNamespace(query="notice period for contractors")
    hit = semantic_cache.CacheLookup(["a"], 0.98, [0.1] * 384)
    with patch.object(rag, "is_test_environment", return_value=False), \
         patch.object(rag.semantic_cache, "lookup", return_value=hit), \
         patch.object(rag, "fetch_chunks_by_ids", new=AsyncMock(return_value=[{"id": "a", "text": "t"}])), \
         patch.object(rag, "rerank_chunks", return_value=[_scored(0.9)]), \
         patch.object(rag, "internal_knowledge_search", new=AsyncMock()) as search:
        result, citations = await rag.run(task, _ctx())
    assert result.cache_hit is True
    assert result.confidence == ConfidenceLevel.HIGH
    assert citations == ["[Doc, p. 1]"]
    search.assert_not_awaited()


@pytest.mark.asyncio
async def test_cache_hit_that_reranks_low_falls_back_to_search():
    task = SimpleNamespace(query="notice period for contractors")
    hit = semantic_cache.CacheLookup(["a"], 0.98, [0.1] * 384)
    fresh = rag.SearchResult(query=task.query, confidence=ConfidenceLevel.HIGH, chunks=[_scored(0.8)], top_score=0.8)
    with patch.object(rag, "is_test_environment", return_value=False), \
         patch.object(rag.semantic_cache, "lookup", return_value=hit), \
         patch.object(rag.semantic_cache, "store") as store, \
         patch.object(rag, "fetch_chunks_by_ids", new=AsyncMock(return_value=[{"id": "a", "text": "t"}])), \
         patch.object(rag, "rerank_chunks", return_value=[_scored(0.3)]), \
         patch.object(rag, "internal_knowledge_search", new=AsyncMock(return_value=fresh)):
        result, _ = await rag.run(task, _ctx())
    assert result is fresh
    store.assert_called_once()


@pytest.mark.asyncio
async def test_repeated_question_marked_as_follow_up_still_uses_the_cache_but_is_not_stored():
    """The router may flag a pasted-twice question as referring to the earlier turn, which seeds the
    earlier chunks. It must still be able to hit; a miss with seeds is not stored."""
    task = SimpleNamespace(query="notice period for contractors")
    hit = semantic_cache.CacheLookup(["a"], 0.99, [0.1] * 384)
    ctx = ExecutorContext(client=MagicMock(), session=AsyncMock(), user=_user(), trace=TurnTrace(),
                          cacheable=True, seed_chunk_ids=["a"])
    with patch.object(rag, "is_test_environment", return_value=False), \
         patch.object(rag.semantic_cache, "lookup", return_value=hit), \
         patch.object(rag, "fetch_chunks_by_ids", new=AsyncMock(return_value=[{"id": "a", "text": "t"}])), \
         patch.object(rag, "rerank_chunks", return_value=[_scored(0.9)]), \
         patch.object(rag, "internal_knowledge_search", new=AsyncMock()) as search:
        result, _ = await rag.run(task, ctx)
    assert result.cache_hit is True
    search.assert_not_awaited()

    miss = semantic_cache.CacheLookup([], 0.5, [0.1] * 384)
    fresh = rag.SearchResult(query=task.query, confidence=ConfidenceLevel.HIGH, chunks=[_scored(0.8)], top_score=0.8)
    with patch.object(rag, "is_test_environment", return_value=False), \
         patch.object(rag.semantic_cache, "lookup", return_value=miss), \
         patch.object(rag.semantic_cache, "store") as store, \
         patch.object(rag, "fetch_chunks_by_ids", new=AsyncMock(return_value=[{"id": "a", "text": "t"}])), \
         patch.object(rag, "internal_knowledge_search", new=AsyncMock(return_value=fresh)):
        await rag.run(task, ctx)
    store.assert_not_called()
