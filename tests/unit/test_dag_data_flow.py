"""
Unit tests for structured typed upstream DAG data propagation (Task 7).
Tests verify:
  1. extract_upstream_context extracts issue_numbers, pr_numbers, file_paths, drive_file_ids/names, summaries
  2. GITHUB_SEARCH consumes upstream issue_numbers/file_paths without truncation
  3. DRIVE_SEARCH consumes upstream drive_file_ids directly via read_file_text
  4. ACTION_WORKFLOW receives full structured upstream_entities and derived_context (>200 chars preserved)
"""
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.models.chat import PlanTask, PlanTaskType, ToolAction
from backend.models.enums import ClearanceLevel, Role
from backend.models.user import User
from backend.services.orchestration.dag_orchestrator import execute_task, extract_upstream_context


def _make_eng_user() -> User:
    return User(
        name="Eng User",
        username="eng_flow",
        email="aadishpcs@gmail.com",
        role=Role.EMPLOYEE,
        department="Engineering",
        clearance_level=ClearanceLevel.INTERNAL,
    )


class TestDagStructuredDataFlow:
    """Tests for typed UpstreamContext extraction and consumption across DAG edges."""

    def test_extract_upstream_context_parses_all_entities(self):
        scoped = {
            1: {
                "issues": [{"number": 42, "title": "Auth bug", "body": "Occurs on OAuth callback"}],
                "repo_files": ["backend/auth.py"],
            },
            2: {
                "pull_requests": [{"number": 19, "title": "Fix OAuth"}],
                "files": [{"id": "drive-abc", "name": "Architecture.pdf"}],
            },
        }
        ctx = extract_upstream_context(scoped)
        assert ctx.issue_numbers == [42]
        assert ctx.pr_numbers == [19]
        assert "backend/auth.py" in ctx.file_paths
        assert ctx.drive_file_ids == ["drive-abc"]
        assert ctx.drive_file_names == ["Architecture.pdf"]
        assert any("Issue #42" in s for s in ctx.summaries)

    @pytest.mark.asyncio
    async def test_github_task_consumes_upstream_issue_and_file(self):
        user = _make_eng_user()
        upstream = {
            1: {
                "status": "SUCCESS",
                "issues": [{"number": 77, "title": "Rate limit bug"}],
                "repo_files": ["backend/core/rate_limiter.py"],
            }
        }
        task = PlanTask(
            id=2,
            type=PlanTaskType.GITHUB_SEARCH,
            tool_action=ToolAction.GITHUB_ISSUE_COMMENTS,
            query="Fetch comments from that issue",
            depends_on=[1],
        )

        with patch(
            "backend.services.integrations.github_service.github_service.get_issue_comments",
            new_callable=AsyncMock,
            return_value={"status": "SUCCESS", "repository": "org/repo", "comments": []},
        ) as mock_comments:
            await execute_task(task, MagicMock(), AsyncMock(), user, upstream)

        mock_comments.assert_awaited_once_with(issue_number=77)

    @pytest.mark.asyncio
    async def test_drive_task_reads_upstream_drive_file_id(self):
        user = User(
            name="HR User",
            username="hr_flow",
            email="aadishpcs@gmail.com",
            role=Role.EMPLOYEE,
            department="HR",
            clearance_level=ClearanceLevel.INTERNAL,
        )
        upstream = {
            1: {
                "status": "SUCCESS",
                "files": [{"id": "drv-999", "name": "Leave_Policy.pdf", "webViewLink": "https://drive/drv-999"}],
            }
        }
        task = PlanTask(
            id=2,
            type=PlanTaskType.DRIVE_SEARCH,
            tool_action=ToolAction.DRIVE_READ_FILE,
            query="Read the policy document found above",
            depends_on=[1],
        )

        with patch(
            "backend.services.integrations.google_drive_service.google_drive_service.read_file_text",
            new_callable=AsyncMock,
            return_value={"status": "SUCCESS", "id": "drv-999", "content": "Annual leave is 22 days.", "webViewLink": "https://drive/drv-999"},
        ) as mock_read:
            out, cites = await execute_task(task, MagicMock(), AsyncMock(), user, upstream)

        mock_read.assert_awaited_once_with("drv-999")
        assert out["opened_file"]["content"] == "Annual leave is 22 days."
        assert "https://drive/drv-999" in cites

    @pytest.mark.asyncio
    async def test_action_workflow_preserves_full_upstream_context_no_200_truncation(self):
        user = _make_eng_user()
        long_text = "A" * 250 + " ₹2,500 meal allowance rule."
        upstream = {1: long_text}
        task = PlanTask(
            id=2,
            type=PlanTaskType.ACTION_WORKFLOW,
            query="Create reimbursement request",
            depends_on=[1],
        )
        fake_draft = MagicMock()
        fake_draft.draft_id = "00000000-0000-0000-0000-000000000001"
        fake_draft.ttl_seconds_remaining = 900
        fake_draft.project_key = "FNA"
        fake_draft.department = "Finance"
        fake_draft.title = "Reimbursement"
        fake_draft.model_dump = MagicMock(return_value={"draft_id": str(fake_draft.draft_id)})

        with patch(
            "backend.services.orchestration.action_engine.action_engine.create_draft",
            new_callable=AsyncMock,
            return_value=fake_draft,
        ) as mock_create:
            out, _ = await execute_task(task, MagicMock(), AsyncMock(), user, upstream)

        assert "₹2,500 meal allowance rule." in out["derived_context"]
        req_passed = mock_create.call_args[0][2]
        assert "upstream_entities" in req_passed.domain_fields
