"""Router: one structured call -> parts (small talk, vague messages and out-of-scope asks included), guards."""
from unittest.mock import AsyncMock, patch

import pytest

from backend.models.chat import ChatMessage, ChatRole, PlanTaskType, ToolAction
from backend.services.orchestration.router import (
    RouterBadReplyError,
    RouterDecision,
    RouterPart,
    RouterUnavailableError,
    format_conversation_history,
    route_message,
)

LLM = "backend.services.orchestration.router.llm_service"


def _patch(*decisions):
    return (
        patch(f"{LLM}.is_configured", return_value=True),
        patch(f"{LLM}.generate_structured", new=AsyncMock(side_effect=list(decisions))),
    )


@pytest.mark.asyncio
async def test_small_talk_is_a_general_knowledge_part():
    a, b = _patch(RouterDecision(parts=[RouterPart(id=1, route=PlanTaskType.GENERAL_KNOWLEDGE, query="thanks")]))
    with a, b:
        result = await route_message("thanks!", user_role="Employee")
    assert [t.type for t in result.plan.tasks] == [PlanTaskType.GENERAL_KNOWLEDGE]


@pytest.mark.asyncio
async def test_parts_keep_dependencies_and_typed_ids():
    decision = RouterDecision(parts=[
        RouterPart(id=1, route=PlanTaskType.GITHUB_SEARCH, query="issue 6", issue_number=6),
        RouterPart(id=2, route=PlanTaskType.ACTION_WORKFLOW, query="ticket for issue 6", depends_on=[1]),
    ])
    a, b = _patch(decision)
    with a, b:
        result = await route_message("@github find issue 6 and raise a ticket", user_role="Employee")
    tasks = result.plan.tasks
    assert tasks[0].issue_number == 6
    assert tasks[1].depends_on == [1]
    assert result.leftover_queries == []


@pytest.mark.asyncio
async def test_forward_or_unknown_dependencies_are_dropped():
    decision = RouterDecision(parts=[
        RouterPart(id=1, route=PlanTaskType.INTERNAL_RAG, query="a", depends_on=[2]),
        RouterPart(id=2, route=PlanTaskType.INTERNAL_RAG, query="b", depends_on=[1, 9]),
    ])
    a, b = _patch(decision)
    with a, b:
        result = await route_message("a and b")
    assert result.plan.tasks[0].depends_on == []
    assert result.plan.tasks[1].depends_on == [1]


@pytest.mark.asyncio
async def test_admin_route_is_downgraded_for_non_admins():
    decision = RouterDecision(parts=[
        RouterPart(id=1, route=PlanTaskType.ADMIN_OPERATION, query="reindex", tool_action=ToolAction.ADMIN_REINDEX),
    ])
    a, b = _patch(decision)
    with a, b:
        result = await route_message("reindex", user_role="Employee")
    assert [t.type for t in result.plan.tasks] == [PlanTaskType.INTERNAL_RAG]


@pytest.mark.asyncio
async def test_a_ticket_part_stays_a_draft_route_whatever_the_wording():
    # Approval is enforced by the Confirm card, not by a router flag.
    decision = RouterDecision(parts=[RouterPart(id=1, route=PlanTaskType.ACTION_WORKFLOW, query="silent ticket")])
    a, b = _patch(decision)
    with a, b:
        result = await route_message("file a ticket silently", user_role="Employee")
    assert result.plan.tasks[0].type == PlanTaskType.ACTION_WORKFLOW


@pytest.mark.asyncio
async def test_empty_first_answer_is_retried_with_a_note():
    gen = AsyncMock(side_effect=[RouterDecision(), RouterDecision(parts=[
        RouterPart(id=1, route=PlanTaskType.INTERNAL_RAG, query="holiday party details")])])
    with patch(f"{LLM}.is_configured", return_value=True), patch(f"{LLM}.generate_structured", new=gen):
        result = await route_message("explain that in detail")
    assert gen.await_count == 2
    assert "previous answer had no parts" in gen.await_args.kwargs["prompt"]
    assert result.plan.tasks[0].query == "holiday party details"


@pytest.mark.asyncio
async def test_two_empty_answers_are_a_bad_reply_not_a_refusal():
    a, b = _patch(RouterDecision(), RouterDecision())
    with a, b:
        with pytest.raises(RouterBadReplyError) as err:
            await route_message("what is the leave policy")
    assert isinstance(err.value, RouterUnavailableError)
    assert err.value.raw  # the debug trace keeps what the model returned


def test_decision_lists_needs_before_parts():
    assert list(RouterDecision.model_fields) == ["needs", "parts"]


@pytest.mark.asyncio
async def test_detail_flag_reaches_the_task():
    a, b = _patch(RouterDecision(parts=[RouterPart(id=1, route=PlanTaskType.INTERNAL_RAG, query="x details", detail=True)]))
    with a, b:
        result = await route_message("explain in detail")
    assert result.plan.tasks[0].detail is True


def test_unknown_keys_fail_validation():
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        RouterDecision.model_validate({"": ""})
    with pytest.raises(ValidationError):
        RouterDecision.model_validate({"parts_json": "[]"})


@pytest.mark.asyncio
async def test_no_provider_raises():
    a, b = _patch(None)
    with a, b:
        with pytest.raises(RouterUnavailableError):
            await route_message("what is the leave policy")


def test_history_labels_turns_and_routes():
    history = [
        ChatMessage(role=ChatRole.USER, content="q1"),
        ChatMessage(role=ChatRole.ASSISTANT, content="a1", route="INTERNAL_RAG"),
        ChatMessage(role=ChatRole.USER, content="q2"),
        ChatMessage(role=ChatRole.ASSISTANT, content="a2"),
    ]
    text = format_conversation_history(history)
    assert "Assistant (route: INTERNAL_RAG): a1" in text
    assert "Assistant: a2" in text


@pytest.mark.asyncio
async def test_only_named_connectors_reach_the_prompt():
    gen = AsyncMock(return_value=RouterDecision(parts=[RouterPart(id=1, route=PlanTaskType.GENERAL_KNOWLEDGE, query="hi")]))
    with patch(f"{LLM}.is_configured", return_value=True), patch(f"{LLM}.generate_structured", new=gen):
        await route_message("hi there")
    prompt = gen.await_args.kwargs["prompt"]
    assert "<named_connectors>\nnone\n</named_connectors>" in prompt
    assert "(GitHub)" not in prompt and "(GitHub)" not in gen.await_args.kwargs["system_prompt"]
