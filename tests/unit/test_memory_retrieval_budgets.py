"""Memory reading budgets and the no-id delete, checked against a fake store (no DB, no Qdrant)."""

from types import SimpleNamespace
from typing import List, Optional
import uuid

import pytest

from backend.services.memory.manager.operations import DELETE_CANDIDATE_LIMIT, execute_operation
from backend.services.memory.manager.retriever import retrieve_relevant_user_memories
from backend.services.memory.manager.types import (
    MEMORY_RETRIEVAL_THRESHOLD,
    MemoryCommandResult,
    build_factual_summary,
)
from backend.services.memory.prompts import MemoryOpType, PlannedMemoryOperation


def _mem(content: str, category: str):
    return SimpleNamespace(id=uuid.uuid4(), content=content, category=category)


class FakeStore:
    def __init__(self, prefs: List[str], hits: list, non_pref_count: Optional[int] = None):
        self.prefs = prefs
        self.hits = hits
        self.non_pref_count = len(hits) if non_pref_count is None else non_pref_count
        self.search_calls: list = []
        self.deleted_ids: list = []

    async def get_active_preferences(self, session, user_id, limit=8):
        return self.prefs[:limit]

    async def get_active_non_pref_count(self, session, user_id):
        return self.non_pref_count

    async def semantic_search(self, session, client, user_id, query, *, limit=5, threshold=0.52,
                              categories=None, exclude_categories=None):
        self.search_calls.append({
            "limit": limit, "threshold": threshold,
            "categories": categories, "exclude_categories": exclude_categories,
        })
        excluded = set(exclude_categories or ())
        return [(m, 0.9) for m in self.hits if m.category not in excluded][:limit]

    async def bulk_delete_memories(self, session, client, user_id, memory_ids=None, delete_all=False):
        self.deleted_ids.extend(memory_ids or [])
        return []


USER = SimpleNamespace(id=uuid.uuid4())


@pytest.mark.asyncio
async def test_eight_preferences_still_leave_room_for_five_similarity_hits():
    prefs = [f"Preference {i}" for i in range(8)]
    hits = [_mem(f"Project fact {i}", "project_context") for i in range(7)]
    store = FakeStore(prefs, hits)

    out = await retrieve_relevant_user_memories(store, None, None, USER, "continue my project")

    pref_lines = [line for line in out if line.startswith("[preference]")]
    other_lines = [line for line in out if not line.startswith("[preference]")]
    assert len(pref_lines) == 8
    assert len(other_lines) == 5
    assert len(out) == 13


@pytest.mark.asyncio
async def test_similarity_search_excludes_preferences_so_they_are_not_repeated():
    prefs = ["Prefers concise answers."]
    hits = [
        _mem("Prefers concise answers.", "preference"),
        _mem("Prefers dark mode.", "preference"),
        _mem("Uses FastAPI.", "tech_stack"),
    ]
    store = FakeStore(prefs, hits, non_pref_count=1)

    out = await retrieve_relevant_user_memories(store, None, None, USER, "which framework do I use")

    assert store.search_calls[0]["exclude_categories"] == ["preference"]
    assert store.search_calls[0]["threshold"] == MEMORY_RETRIEVAL_THRESHOLD
    assert out == ["[preference] Prefers concise answers.", "[tech_stack] Uses FastAPI."]


@pytest.mark.asyncio
async def test_custom_budgets_are_respected():
    prefs = [f"Preference {i}" for i in range(8)]
    hits = [_mem(f"Fact {i}", "general") for i in range(7)]
    store = FakeStore(prefs, hits)

    out = await retrieve_relevant_user_memories(
        store, None, None, USER, "anything", max_preferences=3, max_semantic=2,
    )

    assert sum(line.startswith("[preference]") for line in out) == 3
    assert sum(line.startswith("[general]") for line in out) == 2


@pytest.mark.asyncio
async def test_delete_without_id_asks_which_one_and_deletes_nothing():
    candidates = [_mem("Uses MongoDB at work.", "tech_stack"), _mem("Used MongoDB in college.", "general")]
    store = FakeStore([], candidates)
    result = MemoryCommandResult()
    op = PlannedMemoryOperation(op=MemoryOpType.DELETE, search_query="MongoDB")

    await execute_operation(store, None, None, USER, op, {}, None, None, result)

    assert store.deleted_ids == []
    assert result.deleted == []
    assert result.actions_performed == ["CLARIFY"]
    question = result.clarification_question or ""
    assert "Which of these memories should I delete?" in question
    assert "Uses MongoDB at work." in question
    assert "Used MongoDB in college." in question
    call = store.search_calls[0]
    assert call["limit"] == DELETE_CANDIDATE_LIMIT
    assert call["threshold"] == MEMORY_RETRIEVAL_THRESHOLD
    # The summary shows the question, not "No matching memories".
    assert "No matching memories" not in build_factual_summary(result)


@pytest.mark.asyncio
async def test_delete_without_id_and_no_candidates_reports_nothing_found():
    store = FakeStore([], [])
    result = MemoryCommandResult()
    op = PlannedMemoryOperation(op=MemoryOpType.DELETE, search_query="something never saved")

    await execute_operation(store, None, None, USER, op, {}, None, None, result)

    assert store.deleted_ids == []
    assert result.clarification_question is None
    assert result.actions_performed == ["DELETE"]
    assert "No matching memories were found to delete." in build_factual_summary(result)


@pytest.mark.asyncio
async def test_delete_with_owned_id_still_deletes_directly():
    target = _mem("Uses MongoDB.", "tech_stack")
    store = FakeStore([], [])
    result = MemoryCommandResult()
    op = PlannedMemoryOperation(op=MemoryOpType.DELETE, target_memory_ids=[str(target.id)], search_query="MongoDB")

    await execute_operation(store, None, None, USER, op, {str(target.id): target}, None, None, result)

    assert store.deleted_ids == [target.id]
    assert store.search_calls == []
    assert result.clarification_question is None
