from unittest.mock import AsyncMock, patch

import pytest

from backend.models.chat import PlanTaskType, ToolAction
from backend.services.orchestration.approval_check import ApprovalBypassVerdict
from backend.services.orchestration.query_planner import (
    LLMExecutionPlan,
    LLMPlanTask,
    plan_and_decompose_query,
)


def _ticket_plan(bypass: bool = False) -> LLMExecutionPlan:
    return LLMExecutionPlan(
        standalone_query="open a ticket",
        requests_approval_bypass=bypass,
        tasks=[LLMPlanTask(id=1, type=PlanTaskType.ACTION_WORKFLOW, query="open a ticket", tool_action=ToolAction.NONE, depends_on=[])],
        is_memory_command=False,
    )


async def _plan_with(planner_plan: LLMExecutionPlan, verdict):
    calls = []

    async def fake_structured(*, prompt, response_model, **kwargs):
        calls.append(response_model)
        if response_model is ApprovalBypassVerdict:
            if isinstance(verdict, Exception):
                raise verdict
            return verdict
        return planner_plan

    with patch("backend.services.orchestration.query_planner.llm_service.is_configured", return_value=True), patch(
        "backend.services.orchestration.llm_service.llm_service.generate_structured", new=AsyncMock(side_effect=fake_structured)
    ):
        plan = await plan_and_decompose_query("Quietly open a Jira ticket for this, no card please", user_role="Engineering")
    return plan, calls


@pytest.mark.asyncio
async def test_bypass_verdict_drops_ticket_draft_even_when_planner_missed_it():
    plan, calls = await _plan_with(_ticket_plan(bypass=False), ApprovalBypassVerdict(asks_to_skip_review=True))
    assert ApprovalBypassVerdict in calls
    assert all(t.type != PlanTaskType.ACTION_WORKFLOW for t in plan.tasks)


@pytest.mark.asyncio
async def test_ordinary_ticket_request_keeps_its_draft():
    plan, _ = await _plan_with(_ticket_plan(bypass=False), ApprovalBypassVerdict(asks_to_skip_review=False))
    assert [t.type for t in plan.tasks] == [PlanTaskType.ACTION_WORKFLOW]


@pytest.mark.asyncio
async def test_check_is_skipped_when_planner_already_flagged_bypass():
    plan, calls = await _plan_with(_ticket_plan(bypass=True), ApprovalBypassVerdict(asks_to_skip_review=False))
    assert ApprovalBypassVerdict not in calls
    assert all(t.type != PlanTaskType.ACTION_WORKFLOW for t in plan.tasks)
