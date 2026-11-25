"""
Unit tests for confirm_draft row-level locking and two-phase commit (Task 1).
Tests verify:
  1. CONFIRMING intermediate state is a valid ActionDraftStatus value
  2. SELECT ... FOR UPDATE row locking is issued on confirm_draft
  3. Concurrent confirm on CONFIRMING state raises ActionError immediately without calling Jira
  4. Jira failure path marks ticket OUTBOX_PENDING with jira_key=None and jira_url=None (no fake key/URL)
  5. IntegrityError on concurrent Ticket insert resolves cleanly
  6. Ticket.draft_id enforces unique=True and index=True
"""
import uuid
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy.exc import IntegrityError

from backend.models.action_draft import ActionDraft, ActionDraftPayload
from backend.models.enums import ActionDraftStatus, Role, TicketPriority, TicketStatus, TicketTaxonomy
from backend.models.ticket import Ticket
from backend.models.user import User
from backend.services.orchestration.action_engine import ActionEngine, ActionError


def _make_draft(is_committed: bool = False, status: ActionDraftStatus = ActionDraftStatus.PENDING) -> ActionDraft:
    payload = ActionDraftPayload(
        department="Engineering",
        project_key="ENG",
        taxonomy_tier=TicketTaxonomy.SERVICE_REQUEST,
        title="Test ticket",
        description="Description",
        priority=TicketPriority.MEDIUM,
        status=status,
    )
    return ActionDraft(
        id=uuid.uuid4(),
        user_id=uuid.uuid4(),
        action_type="RAISE_TICKET",
        payload=payload.model_dump_json(),
        expires_at=datetime.now(timezone.utc) + timedelta(minutes=10),
        is_committed=is_committed,
    )


def _make_user(draft: ActionDraft) -> User:
    user = MagicMock(spec=User)
    user.id = draft.user_id
    user.role = Role.EMPLOYEE
    user.name = "Test User"
    user.email = "test@example.com"
    return user


class TestConfirmDraftConcurrency:
    """Tests for the concurrent confirm_draft row lock and two-phase commit fix."""

    def test_confirming_status_in_enum(self):
        """CONFIRMING must be a valid ActionDraftStatus value."""
        assert ActionDraftStatus.CONFIRMING == "CONFIRMING"
        assert ActionDraftStatus.CONFIRMING in list(ActionDraftStatus)

    @pytest.mark.asyncio
    async def test_concurrent_confirm_raises_on_confirming_state(self):
        """
        If a draft is already in CONFIRMING state (another request is in-flight),
        a second confirm call must raise ActionError immediately without calling Jira.
        """
        draft = _make_draft(status=ActionDraftStatus.CONFIRMING)
        user = _make_user(draft)

        engine = ActionEngine()
        session = AsyncMock()
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = draft
        session.execute = AsyncMock(return_value=mock_result)

        with patch(
            "backend.services.orchestration.action_engine.jira_service.create_issue",
            new_callable=AsyncMock,
        ) as mock_jira:
            with pytest.raises(ActionError, match="concurrent request"):
                await engine.confirm_draft(session, user, draft.id)
            mock_jira.assert_not_called()

        # Verify FOR UPDATE lock clause was included in SQL statement
        executed_stmt = session.execute.call_args[0][0]
        assert getattr(executed_stmt, "_for_update_arg", None) is not None

    @pytest.mark.asyncio
    async def test_jira_failure_sets_outbox_pending_no_fake_key_or_url(self):
        """
        When Jira API raises, ticket_status must be OUTBOX_PENDING, and both
        jira_key and jira_url must remain None (no fake key/browse URL allocated).
        """
        draft = _make_draft()
        user = _make_user(draft)
        engine = ActionEngine()

        added_objects = []
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = draft

        session = AsyncMock()
        session.execute = AsyncMock(return_value=mock_result)
        session.add = MagicMock(side_effect=lambda obj: added_objects.append(obj))
        session.commit = AsyncMock()
        session.refresh = AsyncMock()

        with patch(
            "backend.services.orchestration.action_engine.jira_service.create_issue",
            new_callable=AsyncMock,
            side_effect=RuntimeError("Jira unreachable"),
        ):
            ticket, response = await engine.confirm_draft(session, user, draft.id)

        assert ticket.status == TicketStatus.OUTBOX_PENDING
        assert ticket.jira_key is None
        assert response.jira_key is None
        assert response.jira_url is None
        assert response.is_committed is True
        assert response.status == ActionDraftStatus.CONFIRMED
        # Two-phase: committed shell before Jira, then finalized after Jira failure
        assert session.commit.await_count == 2

    @pytest.mark.asyncio
    async def test_integrity_error_on_concurrent_insert_resolves_idempotently(self):
        """
        If an IntegrityError occurs on draft_id unique constraint, confirm_draft must
        rollback and return the already-created Ticket if committed.
        """
        draft = _make_draft()
        user = _make_user(draft)
        engine = ActionEngine()

        existing_ticket = Ticket(
            id=uuid.uuid4(),
            user_id=user.id,
            draft_id=draft.id,
            title="Test ticket",
            description="Description",
            department="Engineering",
            status=TicketStatus.CREATED,
            jira_key="Jira-ENG-42",
        )
        committed_draft = _make_draft(is_committed=True, status=ActionDraftStatus.CONFIRMED)
        committed_draft.id = draft.id

        res_initial = MagicMock()
        res_initial.scalar_one_or_none.return_value = draft
        res_ticket = MagicMock()
        res_ticket.scalar_one_or_none.return_value = existing_ticket
        res_draft = MagicMock()
        res_draft.scalar_one_or_none.return_value = committed_draft

        session = AsyncMock()
        session.execute = AsyncMock(side_effect=[res_initial, res_ticket, res_draft])
        session.add = MagicMock()
        session.commit = AsyncMock(side_effect=IntegrityError("stmt", "params", "orig"))
        session.rollback = AsyncMock()

        ticket, response = await engine.confirm_draft(session, user, draft.id)
        session.rollback.assert_awaited_once()
        assert ticket.id == existing_ticket.id
        assert response.status == ActionDraftStatus.CONFIRMED

    def test_draft_id_unique_field_constraint(self):
        """Ticket.draft_id column must enforce unique=True and index=True."""
        table = getattr(Ticket, "__table__", None)
        assert table is not None
        col_obj = table.c.get("draft_id")
        assert col_obj is not None
        assert col_obj.unique is True, "draft_id column must be unique=True"
        assert col_obj.index is True, "draft_id column must be index=True"
