"""Orchestrator: small talk short-circuit, parallel/dependent parts, replan loop, follow-up seeds."""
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
async def test_small_talk_returns_router_reply_without_executors():
    routed = RouteResult(plan=ExecutionPlan(tasks=[PlanTask(id=1, type=PlanTaskType.DIRECT_CHAT, query="hi")],
                                            original_query="hi"), reply="Hey!")
    run = AsyncMock()
    with patch.object(orch, "route_message", new=AsyncMock(return_value=routed)), patch.object(orch, "run_part", new=run):
        res = await orch.orchestrate_turn(MagicMock(), MagicMock(), _user(), "hi")
    assert res.direct_reply == "Hey!"
    run.assert_not_called()


@pytest.mark.asyncio
async def test_dependent_part_waits_and_replan_adds_parts():
    plan = ExecutionPlan(original_query="q", tasks=[
        PlanTask(id=1, type=PlanTaskType.INTERNAL_RAG, query="travel policy"),
        PlanTask(id=2, type=PlanTaskType.DIRECT_CHAT, query="explain", depends_on=[1]),
    ])
    order = []

    async def fake_run(task, ctx):
        order.append(task.id)
        if task.type == PlanTaskType.INTERNAL_RAG:
            return _search(f"c{task.id}"), ["[Travel Policy]"]
        if task.id == 2:
            assert ctx.upstream.summaries, "dependent part must see its input"
        return "DIRECT_CHAT_CONTEXT:\nok", []

    replans = AsyncMock(side_effect=[
        ([PlanTask(id=3, type=PlanTaskType.DRIVE_SEARCH, query="Travel Claims.pdf")], "doc names a Drive file"),
        ([], "enough"),
    ])
    with patch.object(orch, "route_message", new=AsyncMock(return_value=RouteResult(plan=plan))), \
         patch.object(orch, "run_part", new=fake_run), patch.object(orch, "replan", new=replans), \
         patch.object(orch, "async_session", MagicMock()):
        res = await orch.orchestrate_turn(MagicMock(), MagicMock(), _user(), "q")
    assert order[:2] == [1, 2] and 3 in order
    assert res.plan.rounds_executed == 2
    assert res.route.startswith("INTERNAL_RAG")
    assert res.evidence_record["chunk_ids"] == ["c1"]


@pytest.mark.asyncio
async def test_elaborate_follow_up_reuses_chunks_and_stays_on_documents():
    history = [
        ChatMessage(role=ChatRole.USER, content="meal allowance?"),
        ChatMessage(role=ChatRole.ASSISTANT, content="Rs 2500 [1]", route="INTERNAL_RAG",
                    evidence={"chunk_ids": ["old-1", "old-2"]}),
    ]
    plan = ExecutionPlan(original_query="explain in detail",
                         tasks=[PlanTask(id=1, type=PlanTaskType.DIRECT_CHAT, query="meal allowance details")])
    seen = {}

    async def fake_run(task, ctx):
        seen["type"], seen["seeds"] = task.type, ctx.seed_chunk_ids
        return _search(), []

    with patch.object(orch, "route_message", new=AsyncMock(return_value=RouteResult(plan=plan, refers_to_turn=1, elaborate=True))), \
         patch.object(orch, "run_part", new=fake_run), patch.object(orch, "replan", new=AsyncMock(return_value=([], None))):
        res = await orch.orchestrate_turn(MagicMock(), MagicMock(), _user(), "explain in detail", history=history)
    assert seen["type"] == PlanTaskType.INTERNAL_RAG
    assert seen["seeds"] == ["old-1", "old-2"]
    assert res.elaborated is True
