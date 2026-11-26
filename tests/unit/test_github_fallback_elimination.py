"""
Unit tests verifying elimination of hardcoded fallback IDs #88 and #104 (Task 8).
"""
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.models.chat import PlanTask, PlanTaskType, ToolAction
from backend.models.enums import ClearanceLevel, Role
from backend.models.user import User
from backend.services.orchestration.dag_orchestrator import execute_task


def _make_user() -> User:
    return User(
        name="Dev",
        username="dev_user",
        email="aadishpcs@gmail.com",
        role=Role.EMPLOYEE,
        department="Engineering",
        clearance_level=ClearanceLevel.INTERNAL,
    )


class TestGitHubFallbackElimination:
    """Ensures missing issue/PR numbers return INVALID_QUERY rather than querying #88 or #104."""

    @pytest.mark.asyncio
    async def test_issue_comments_without_number_returns_invalid_query(self):
        task = PlanTask(
            id=1,
            type=PlanTaskType.GITHUB_SEARCH,
            tool_action=ToolAction.GITHUB_ISSUE_COMMENTS,
            query="show me comments on the issue",
        )
        with patch(
            "backend.services.integrations.github_service.github_service.get_issue_comments",
            new_callable=AsyncMock,
        ) as mock_comments:
            out, cites = await execute_task(task, MagicMock(), AsyncMock(), _make_user(), {})

        mock_comments.assert_not_called()
        assert out["status"] == "INVALID_QUERY"
        assert "issue number" in out["message"].lower()
        assert cites == []

    @pytest.mark.asyncio
    async def test_pr_diff_without_number_returns_invalid_query(self):
        task = PlanTask(
            id=1,
            type=PlanTaskType.GITHUB_SEARCH,
            tool_action=ToolAction.GITHUB_PR_DIFF,
            query="show me the diff for the pull request",
        )
        with patch(
            "backend.services.integrations.github_service.github_service.get_pr_diff",
            new_callable=AsyncMock,
        ) as mock_diff:
            out, cites = await execute_task(task, MagicMock(), AsyncMock(), _make_user(), {})

        mock_diff.assert_not_called()
        assert out["status"] == "INVALID_QUERY"
        assert "pull request number" in out["message"].lower()
        assert cites == []
