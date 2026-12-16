"""Follow-up pinpointing: refers_to_turn picks the right earlier answer.

The router sees earlier answers numbered from the newest ("Assistant [1]" is the previous answer)
and returns that number; the orchestrator turns it back into a message. These tests check the two
sides agree and that the chosen answer's evidence (not a neighbour's) seeds the follow-up.
No LLM is called.
"""
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.models.chat import ChatMessage, ChatRole, ExecutionPlan, PlanTask, PlanTaskType
from backend.services.orchestration import orchestrator as orch
from backend.services.orchestration.router import (
    RouteResult,
    RouterDecision,
    RouterPart,
    format_conversation_history,
    route_message,
)
from backend.services.retrieval.reranker_service import ConfidenceLevel, ScoredChunk
from backend.services.retrieval.retrieval_service import SearchResult

LLM = "backend.services.orchestration.router.llm_service"


def _user():
    user = MagicMock()
    user.role.value = "Employee"
    return user


def _search():
    chunk = ScoredChunk(chunk_id="new-1", text="text", citation="[Doc]", section="S", department="HR",
                        clearance_level="Internal", score=0.9, payload={})
    return SearchResult(query="q", confidence=ConfidenceLevel.HIGH, chunks=[chunk], top_score=0.9)


def _history():
    """Three answers: travel (documents), laptops (web), leave (records). Newest last."""
    return [
        ChatMessage(role=ChatRole.SYSTEM, content="[Prior Conversation Summary]: user asked about onboarding"),
        ChatMessage(role=ChatRole.USER, content="what is the meal allowance?"),
        ChatMessage(role=ChatRole.ASSISTANT, content="Rs 2500 a day [1]", route="INTERNAL_RAG",
                    evidence={"chunk_ids": ["travel-1", "travel-2"]}),
        ChatMessage(role=ChatRole.USER, content="best laptops under 50000"),
        ChatMessage(role=ChatRole.ASSISTANT, content="Three good picks are ...", route="EXTERNAL_WEB",
                    evidence={"web": [{"url": "https://example.com/laptops", "title": "Laptops"}]}),
        ChatMessage(role=ChatRole.USER, content="how many leaves do I have"),
        ChatMessage(role=ChatRole.ASSISTANT, content="You have 12 leaves.", route="STRUCTURED_LOOKUP"),
    ]


async def _route(message, decision, history):
    with patch(f"{LLM}.is_configured", return_value=True), \
         patch(f"{LLM}.generate_structured", new=AsyncMock(return_value=decision)):
        return await route_message(message, history=history, user_role="Employee")


# ---------- numbering agrees on both sides ----------

@pytest.mark.parametrize("turn,expected", [(1, "You have 12 leaves."), (2, "Three good picks are ..."), (3, "Rs 2500 a day [1]")])
def test_referenced_answer_matches_the_number_the_router_saw(turn, expected):
    history = _history()
    text = format_conversation_history(history)
    assert f"Assistant [{turn}]" in text and expected in text.split(f"Assistant [{turn}]")[1].splitlines()[0]
    assert orch._referenced_answer(history, turn).content == expected


@pytest.mark.parametrize("turn", [0, -1, 4, 99])
def test_new_topic_or_out_of_range_refers_to_nothing(turn):
    assert orch._referenced_answer(_history(), turn) is None


def test_summary_and_user_turns_are_never_counted_as_answers():
    history = _history()
    answers = [m for m in history if m.role == ChatRole.ASSISTANT]
    assert [orch._referenced_answer(history, i) for i in (1, 2, 3)] == list(reversed(answers))


# ---------- the router passes the number through ----------

async def test_router_keeps_refers_to_turn_and_elaborate():
    decision = RouterDecision(parts=[RouterPart(id=1, route=PlanTaskType.INTERNAL_RAG, query="meal allowance in detail")],
                              refers_to_turn=3, elaborate=True)
    result = await _route("explain the meal allowance one in detail", decision, _history())
    assert result.refers_to_turn == 3 and result.elaborate is True


async def test_negative_turn_is_clamped_and_elaborate_needs_a_turn():
    decision = RouterDecision(parts=[RouterPart(id=1, route=PlanTaskType.INTERNAL_RAG, query="x")],
                              refers_to_turn=-2, elaborate=True)
    result = await _route("explain", decision, _history())
    assert result.refers_to_turn == 0
    assert result.elaborate is False


# ---------- the right answer's evidence seeds the follow-up ----------

async def _run(plan, refers, elaborate, history):
    seen = {}

    async def fake_run(task, ctx):
        seen.setdefault("calls", []).append((task.type, list(ctx.seed_chunk_ids), list(ctx.seed_web)))
        return _search(), []

    routed = RouteResult(plan=plan, refers_to_turn=refers, elaborate=elaborate)
    with patch.object(orch, "route_message", new=AsyncMock(return_value=routed)), \
         patch.object(orch, "run_part", new=fake_run), \
         patch.object(orch, "replan", new=AsyncMock(return_value=([], None))):
        res = await orch.orchestrate_turn(MagicMock(), MagicMock(), _user(), plan.original_query, history=history)
    return res, seen["calls"]


async def test_elaborating_on_an_older_document_answer_uses_its_chunks_not_the_newest():
    plan = ExecutionPlan(original_query="explain the meal allowance in detail",
                         tasks=[PlanTask(id=1, type=PlanTaskType.INTERNAL_RAG, query="meal allowance details")])
    res, calls = await _run(plan, refers=3, elaborate=True, history=_history())
    assert calls[0][1] == ["travel-1", "travel-2"]
    assert res.elaborated is True


async def test_follow_up_on_the_web_answer_reuses_its_sources():
    plan = ExecutionPlan(original_query="tell me more about those laptops",
                         tasks=[PlanTask(id=1, type=PlanTaskType.GENERAL_KNOWLEDGE, query="more about the laptops")])
    _, calls = await _run(plan, refers=2, elaborate=True, history=_history())
    task_type, chunk_seeds, web_seeds = calls[0]
    assert task_type == PlanTaskType.EXTERNAL_WEB  # kept on web search, not general knowledge
    assert chunk_seeds == []
    assert [w["url"] for w in web_seeds] == ["https://example.com/laptops"]


async def test_pointing_at_a_records_answer_seeds_nothing():
    plan = ExecutionPlan(original_query="explain that in detail",
                         tasks=[PlanTask(id=1, type=PlanTaskType.INTERNAL_RAG, query="leave balance explained")])
    res, calls = await _run(plan, refers=1, elaborate=True, history=_history())
    assert calls[0][1] == [] and calls[0][2] == []
    assert res.elaborated is False


async def test_wrong_number_would_seed_a_different_answer():
    # Guards against an off-by-one: turn 1 here is the records answer, which has no chunks, so a
    # follow-up meant for the travel answer only gets its chunks with refers_to_turn=3.
    plan = ExecutionPlan(original_query="explain in detail",
                         tasks=[PlanTask(id=1, type=PlanTaskType.INTERNAL_RAG, query="meal allowance details")])
    _, calls_wrong = await _run(plan.model_copy(deep=True), refers=1, elaborate=True, history=_history())
    _, calls_right = await _run(plan.model_copy(deep=True), refers=3, elaborate=True, history=_history())
    assert calls_wrong[0][1] == []
    assert calls_right[0][1] == ["travel-1", "travel-2"]
