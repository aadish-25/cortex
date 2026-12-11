import pytest
from unittest.mock import patch

from backend.models.chat import ChatMessage, ChatRole, PlanTaskType
from backend.services.orchestration.query_planner import (
    PlannerUnavailableError,
    plan_and_decompose_query,
)


@pytest.mark.asyncio
async def test_planner_without_llm_raises_unavailable():
    """With no LLM provider the planner fails loudly instead of routing by keywords."""
    with patch("backend.services.orchestration.query_planner.llm_service.is_configured", return_value=False):
        with pytest.raises(PlannerUnavailableError):
            await plan_and_decompose_query("Summarize engineering workstation policy")


def test_format_conversation_history_with_compaction():
    """Verifies conversation history incorporates rolling executive summaries."""
    from backend.services.orchestration.query_planner import format_conversation_history

    history = [
        ChatMessage(role=ChatRole.USER, content="Can contractors use MacBook Pro?"),
        ChatMessage(role=ChatRole.ASSISTANT, content="Contractors are issued standard ThinkPads."),
    ]
    formatted = format_conversation_history(
        history=history,
        summary="User is an Engineering manager discussing hardware provisioning."
    )
    assert "[Prior Conversation Summary]: User is an Engineering manager discussing hardware provisioning." in formatted
    assert "User: Can contractors use MacBook Pro?" in formatted
    assert "Assistant: Contractors are issued standard ThinkPads." in formatted


@pytest.mark.llm  # needs the planner LLM (there is no offline keyword planner)
@pytest.mark.asyncio
async def test_github_followup_security_issues_continuity():
    """
    Verifies that follow-up questions about security issues or bugs in a GitHub-focused
    conversation are routed to GITHUB_SEARCH (resolving context via LLM) rather than INTERNAL_RAG.
    """
    history = [
        ChatMessage(role=ChatRole.USER, content="okey so i want u to insepct the repository code for me"),
        ChatMessage(
            role=ChatRole.ASSISTANT,
            content=(
                "Based on the retrieved context, I have inspected the repository `aadish-25/cortex-testing` and found the following file:\n\n"
                "*   **File:** `auth_service.py`\n"
                "*   **Path:** `backend/auth_service.py`\n"
                "*   **Link:** [View on GitHub](https://github.com/aadish-25/cortex-testing/blob/1cdf2e314d4c8350cced5d35e33c8ef274a1bc15/backend/auth_service.py)\n[1]"
            ),
        ),
    ]
    plan = await plan_and_decompose_query("Are there any security issues?", history=history, user_role="Engineering")
    assert len(plan.tasks) >= 1
    # First check is strictly LLM and must resolve to GITHUB_SEARCH, never INTERNAL_RAG
    assert plan.tasks[0].type == PlanTaskType.GITHUB_SEARCH
    assert "auth_service.py" in plan.tasks[0].query or "aadish-25" in plan.tasks[0].query or "security" in plan.tasks[0].query.lower()


@pytest.mark.llm  # needs the planner LLM (there is no offline keyword planner)
@pytest.mark.asyncio
async def test_action_workflow_first_turn_immediacy():
    """
    Verifies that requesting to raise/create a Jira ticket (e.g. 'rais jira ticket')
    directly plans an ACTION_WORKFLOW task on the very first turn so the ActionCard UI
    is provisioned immediately without intermediate chat deflection.
    """
    history = [
        ChatMessage(role=ChatRole.USER, content="githubnissues page"),
        ChatMessage(
            role=ChatRole.ASSISTANT,
            content=(
                "Based on the retrieved context, here are the open GitHub issues for the `aadish-25/cortex-testing` repository:\n\n"
                "*   **Issue #3: [Tech Debt] Tune PostgreSQL database pool size and idle connection timeout**\n"
                "*   **Issue #2: [Feature] Immediate JWT session revocation via token_version**\n"
                "*   **Issue #1: [Bug] Stripe webhook signature verification fails on duplicate events**\n[1]"
            ),
        ),
    ]
    plan = await plan_and_decompose_query("rais jira ticket", history=history, user_role="Engineering")
    assert len(plan.tasks) >= 1
    # Must immediately plan ACTION_WORKFLOW
    assert plan.tasks[0].type == PlanTaskType.ACTION_WORKFLOW


@pytest.mark.asyncio
async def test_plan_followup_round_proposes_new_tasks_and_deduplicates():
    """Follow-up planner emits deduplicated, RBAC/injection-safe tasks chained onto Round 1 IDs."""
    from unittest.mock import AsyncMock, patch
    from backend.models.chat import PlanTask, PlanTaskType, ToolAction
    from backend.services.orchestration.query_planner import LLMFollowupPlan, LLMPlanTask, plan_followup_round

    completed = [PlanTask(id=1, type=PlanTaskType.GITHUB_SEARCH, tool_action=ToolAction.GITHUB_LIST_ISSUES, query="auth bug")]
    seen = {("GITHUB_SEARCH", "github_list_issues", "auth bug")}
    mock_plan = LLMFollowupPlan(
        is_sufficient=False,
        reasoning="Found issue #42 mentioning auth_service.py; read file before answering.",
        next_tasks=[
            LLMPlanTask(id=99, type=PlanTaskType.GITHUB_SEARCH, tool_action=ToolAction.GITHUB_LIST_ISSUES, query="auth bug"),
            LLMPlanTask(
                id=100,
                type=PlanTaskType.GITHUB_SEARCH,
                tool_action=ToolAction.GITHUB_READ_FILE,
                query="backend/services/auth/auth_service.py",
                depends_on=[1],
            ),
            LLMPlanTask(id=101, type=PlanTaskType.ACTION_WORKFLOW, query="raise jira ticket"),
        ],
    )
    with patch("backend.services.orchestration.query_planner.llm_service.is_configured", return_value=True), \
         patch("backend.services.orchestration.query_planner.llm_service.generate_structured", new=AsyncMock(return_value=mock_plan)):
        new_tasks, note = await plan_followup_round(
            query="Where is the auth bug defined in our repo?",
            completed_tasks=completed,
            observations_summary="<tool_observation>Issue #42 touches backend/services/auth/auth_service.py</tool_observation>",
            next_task_id=2,
            user_role="Employee",
            seen_signatures=seen,
        )

    assert len(new_tasks) == 1
    assert new_tasks[0].id == 2
    assert new_tasks[0].tool_action == ToolAction.GITHUB_READ_FILE
    assert new_tasks[0].depends_on == [1]
    assert "auth_service.py" in (note or "")
