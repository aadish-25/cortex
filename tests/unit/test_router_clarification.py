"""A router decision with no parts must not end the turn as a refusal."""
from unittest.mock import AsyncMock, patch

from backend.models.chat import PlanTaskType
from backend.services.orchestration import router
from backend.services.orchestration.router import RouterDecision, RouterPart, route_message


def _part(route=PlanTaskType.DIRECT_CHAT, query="suggest mouses under 2000"):
    return RouterPart(id=1, route=route, query=query)


async def _route(responses):
    gen = AsyncMock(side_effect=responses)
    with patch.object(router.llm_service, "is_configured", return_value=True), \
         patch.object(router.llm_service, "generate_structured", new=gen):
        result = await route_message("suggest mouses under 2000", user_role="Employee")
    return result, gen


async def test_echoed_refusal_with_a_part_is_planned_not_refused():
    decision = RouterDecision(parts=[_part()], clarification_question=router.ROUTER_REFUSAL_MESSAGE)
    result, gen = await _route([decision])
    assert result.refused is False
    assert result.plan.tasks[0].type == PlanTaskType.DIRECT_CHAT
    assert result.plan.tasks[0].needs_clarification is False
    assert gen.await_count == 1


async def test_clarification_only_is_retried_and_planned_on_second_try():
    first = RouterDecision(clarification_question=router.ROUTER_REFUSAL_MESSAGE)
    second = RouterDecision(parts=[_part(PlanTaskType.INTERNAL_RAG, "answer engine in SRS")])
    result, gen = await _route([first, second])
    assert gen.await_count == 2
    assert "previous answer had no parts" in gen.await_args.kwargs["prompt"]
    assert result.refused is False
    assert result.plan.tasks[0].type == PlanTaskType.INTERNAL_RAG


async def test_empty_twice_with_echoed_refusal_is_refused():
    empty = RouterDecision(clarification_question=router.ROUTER_REFUSAL_MESSAGE)
    result, gen = await _route([empty, empty])
    assert gen.await_count == 2
    assert result.refused is True
    assert result.plan.tasks[0].needs_clarification is True


async def test_real_clarification_question_is_kept():
    question = RouterDecision(clarification_question="Which policy do you mean?")
    result, gen = await _route([question])
    assert gen.await_count == 1
    assert result.refused is False
    assert result.plan.tasks[0].clarification_question == "Which policy do you mean?"
