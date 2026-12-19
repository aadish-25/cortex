"""Orchestrator: small talk as a part, parallel/dependent parts, follow-ups as plain searches."""
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.models.chat import ChatMessage, ChatRole, ExecutionPlan, PlanTask, PlanTaskType
from backend.services.orchestration import orchestrator as orch
from backend.services.orchestration.router import RouteResult
from backend.services.retrieval.reranker_service import ConfidenceLevel, ScoredChunk
from backend.services.retrieval.retrieval_service import SearchResult


def _user():
    user = MagicMock()
    user.role.value = "Employee"
    return user


def _search(chunk_id="c1", confidence=ConfidenceLevel.HIGH):
    chunk = ScoredChunk(chunk_id=chunk_id, text="Meal allowance is Rs 2500.", citation="[Travel Policy]",
                        section="Meals", department="HR", clearance_level="Internal", score=0.9, payload={})
    return SearchResult(query="meal", confidence=confidence, chunks=[chunk], top_score=0.9)


@pytest.mark.asyncio
async def test_small_talk_runs_as_a_general_knowledge_part():
    routed = RouteResult(plan=ExecutionPlan(tasks=[PlanTask(id=1, type=PlanTaskType.GENERAL_KNOWLEDGE, query="hi")],
                                            original_query="hi"))
    run = AsyncMock(return_value=("GENERAL_KNOWLEDGE_CONTEXT:\nok", []))
    with patch.object(orch, "route_message", new=AsyncMock(return_value=routed)), patch.object(orch, "run_part", new=run):
        res = await orch.orchestrate_turn(MagicMock(), MagicMock(), _user(), "hi")
    assert res.route == "GENERAL_KNOWLEDGE"
    run.assert_awaited_once()


@pytest.mark.asyncio
async def test_dependent_part_waits_for_its_input_and_no_extra_round_runs():
    plan = ExecutionPlan(original_query="q", tasks=[
        PlanTask(id=1, type=PlanTaskType.INTERNAL_RAG, query="travel policy"),
        PlanTask(id=2, type=PlanTaskType.GENERAL_KNOWLEDGE, query="explain", depends_on=[1]),
    ])
    order = []

    async def fake_run(task, ctx):
        order.append(task.id)
        if task.type == PlanTaskType.INTERNAL_RAG:
            return _search(f"c{task.id}", ConfidenceLevel.FUZZY), ["[Travel Policy]"]
        assert ctx.upstream.summaries, "dependent part must see its input"
        return "GENERAL_KNOWLEDGE_CONTEXT:\nok", []

    with patch.object(orch, "route_message", new=AsyncMock(return_value=RouteResult(plan=plan))), \
         patch.object(orch, "run_part", new=fake_run), patch.object(orch, "async_session", MagicMock()):
        res = await orch.orchestrate_turn(MagicMock(), MagicMock(), _user(), "q")
    assert order == [1, 2]
    assert res.route.startswith("INTERNAL_RAG")
    assert res.evidence_record["chunk_ids"] == ["c1"]


@pytest.mark.asyncio
async def test_follow_up_is_a_plain_search_on_the_routers_query():
    history = [
        ChatMessage(role=ChatRole.USER, content="meal allowance?"),
        ChatMessage(role=ChatRole.ASSISTANT, content="Rs 2500 [1]", route="INTERNAL_RAG",
                    evidence={"chunk_ids": ["old-1", "old-2"]}),
    ]
    plan = ExecutionPlan(original_query="explain in detail",
                         tasks=[PlanTask(id=1, type=PlanTaskType.INTERNAL_RAG, query="meal allowance details")])
    seen = {}

    async def fake_run(task, ctx):
        seen["query"], seen["cacheable"] = task.query, ctx.cacheable
        assert not hasattr(ctx, "seed_chunk_ids")
        return _search(), []

    with patch.object(orch, "route_message", new=AsyncMock(return_value=RouteResult(plan=plan))), \
         patch.object(orch, "run_part", new=fake_run):
        await orch.orchestrate_turn(MagicMock(), MagicMock(), _user(), "explain in detail", history=history)
    assert seen == {"query": "meal allowance details", "cacheable": True}
