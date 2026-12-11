"""
Unit tests for Jira outbox recovery worker (Task 9 + crash recovery guard).
Each ticket is claimed with its own single-row query, so every session mock ends with an empty
claim that stops the drain loop.
Tests verify:
  1. drain_jira_outbox retries OUTBOX_PENDING tickets with exponential backoff
  2. Successful retry marks Ticket.status = CREATED with real Jira key & completes linked ActionDraft
  3. Fresh CONFIRMING drafts (< grace window) are skipped so outbox does not double-dispatch live confirms
  4. Stale CONFIRMING drafts (> grace window) are crash-recovered and marked is_committed=True / CONFIRMED
  5. Exhausted failures leave ticket OUTBOX_PENDING with jira_key=None (never invents fake keys)
"""
from datetime import datetime, timedelta, timezone
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.models.action_draft import ActionDraft, ActionDraftPayload
from backend.models.enums import ActionDraftStatus, TicketPriority, TicketStatus, TicketTaxonomy
from backend.models.ticket import Ticket
from backend.models.user import User
from backend.worker.jira_outbox_worker import OUTBOX_CRASH_RECOVERY_AGE_SECONDS, drain_jira_outbox


class TestJiraOutboxWorker:
    """Tests for OUTBOX_PENDING ticket drainage, exponential backoff, and crash recovery."""

    @pytest.mark.asyncio
    async def test_drain_retries_with_exponential_backoff_and_succeeds(self):
        user_id = uuid.uuid4()
        draft_id = uuid.uuid4()
        ticket = Ticket(
            id=uuid.uuid4(),
            user_id=user_id,
            draft_id=draft_id,
            title="VPN outage",
            description="Cannot connect",
            department="Engineering",
            status=TicketStatus.OUTBOX_PENDING,
            jira_key=None,
        )
        draft = ActionDraft(
            id=draft_id,
            user_id=user_id,
            action_type="RAISE_TICKET",
            payload=ActionDraftPayload(
                department="Engineering",
                project_key="ENG",
                taxonomy_tier=TicketTaxonomy.INCIDENT,
                title="VPN outage",
                description="Cannot connect",
                priority=TicketPriority.HIGH,
                status=ActionDraftStatus.CONFIRMED,
            ).model_dump_json(),
            expires_at=ticket.created_at,
            is_committed=True,
        )
        user = MagicMock(spec=User)
        user.id = user_id
        user.name = "Alice"
        user.email = "alice@enterprise.local"

        res_tickets = MagicMock()
        res_tickets.scalar_one_or_none.return_value = ticket
        res_empty = MagicMock()
        res_empty.scalar_one_or_none.return_value = None
        res_draft = MagicMock()
        res_draft.scalar_one_or_none.return_value = draft
        res_user = MagicMock()
        res_user.scalar_one_or_none.return_value = user

        session = AsyncMock()
        session.execute = AsyncMock(side_effect=[res_tickets, res_draft, res_user, res_empty])
        session.add = MagicMock()
        session.commit = AsyncMock()

        sleep_delays = []

        async def fake_sleep(secs):
            sleep_delays.append(secs)

        with patch(
            "backend.worker.jira_outbox_worker.jira_service.create_issue",
            new_callable=AsyncMock,
            side_effect=[
                RuntimeError("503 temporary outage"),
                {"key": "ENG-99", "url": "https://jira.example/browse/ENG-99"},
            ],
        ) as mock_create, patch("backend.worker.jira_outbox_worker.asyncio.sleep", side_effect=fake_sleep):
            stats = await drain_jira_outbox(session, max_retries=3, base_delay=0.5)

        assert stats["processed"] == 1
        assert stats["succeeded"] == 1
        assert stats["failed"] == 0
        assert mock_create.await_count == 2
        assert sleep_delays == [0.5]
        assert ticket.status == TicketStatus.CREATED
        assert ticket.jira_key == "Jira-ENG-99"
        assert draft.parsed_payload.jira_url == "https://jira.example/browse/ENG-99"
        assert draft.is_committed is True
        assert draft.parsed_payload.status == ActionDraftStatus.CONFIRMED
        session.commit.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_drain_skips_fresh_in_flight_confirming_draft(self):
        user_id = uuid.uuid4()
        draft_id = uuid.uuid4()
        ticket = Ticket(
            id=uuid.uuid4(),
            user_id=user_id,
            draft_id=draft_id,
            title="In-flight",
            description="Live request",
            department="Engineering",
            status=TicketStatus.OUTBOX_PENDING,
            jira_key=None,
            created_at=datetime.now(timezone.utc),
        )
        draft = ActionDraft(
            id=draft_id,
            user_id=user_id,
            action_type="RAISE_TICKET",
            payload=ActionDraftPayload(
                department="Engineering",
                project_key="ENG",
                title="In-flight",
                description="Live request",
                status=ActionDraftStatus.CONFIRMING,
            ).model_dump_json(),
            expires_at=datetime.now(timezone.utc) + timedelta(minutes=10),
            is_committed=False,
        )
        res_tickets = MagicMock()
        res_tickets.scalar_one_or_none.return_value = ticket
        res_empty = MagicMock()
        res_empty.scalar_one_or_none.return_value = None
        res_draft = MagicMock()
        res_draft.scalar_one_or_none.return_value = draft

        session = AsyncMock()
        session.execute = AsyncMock(side_effect=[res_tickets, res_draft, res_empty])

        with patch(
            "backend.worker.jira_outbox_worker.jira_service.create_issue",
            new_callable=AsyncMock,
        ) as mock_create:
            stats = await drain_jira_outbox(session)

        mock_create.assert_not_called()
        assert stats["skipped_in_flight"] == 1
        assert stats["succeeded"] == 0

    @pytest.mark.asyncio
    async def test_drain_recovers_stale_confirming_draft_after_crash(self):
        user_id = uuid.uuid4()
        draft_id = uuid.uuid4()
        stale_ts = datetime.now(timezone.utc) - timedelta(seconds=OUTBOX_CRASH_RECOVERY_AGE_SECONDS + 30)
        ticket = Ticket(
            id=uuid.uuid4(),
            user_id=user_id,
            draft_id=draft_id,
            title="Crashed worker",
            description="Recover me",
            department="Engineering",
            status=TicketStatus.OUTBOX_PENDING,
            jira_key=None,
            created_at=stale_ts,
        )
        draft = ActionDraft(
            id=draft_id,
            user_id=user_id,
            action_type="RAISE_TICKET",
            payload=ActionDraftPayload(
                department="Engineering",
                project_key="ENG",
                title="Crashed worker",
                description="Recover me",
                status=ActionDraftStatus.CONFIRMING,
            ).model_dump_json(),
            expires_at=stale_ts + timedelta(minutes=15),
            is_committed=False,
        )
        res_tickets = MagicMock()
        res_tickets.scalar_one_or_none.return_value = ticket
        res_empty = MagicMock()
        res_empty.scalar_one_or_none.return_value = None
        res_draft = MagicMock()
        res_draft.scalar_one_or_none.return_value = draft
        res_user = MagicMock()
        res_user.scalar_one_or_none.return_value = None

        session = AsyncMock()
        session.execute = AsyncMock(side_effect=[res_tickets, res_draft, res_user, res_empty])
        session.add = MagicMock()
        session.commit = AsyncMock()

        with patch(
            "backend.worker.jira_outbox_worker.jira_service.create_issue",
            new_callable=AsyncMock,
            return_value={"key": "ENG-555", "url": "https://jira.example/browse/ENG-555"},
        ):
            stats = await drain_jira_outbox(session)

        assert stats["succeeded"] == 1
        assert ticket.status == TicketStatus.CREATED
        assert draft.is_committed is True
        assert draft.parsed_payload.status == ActionDraftStatus.CONFIRMED

    @pytest.mark.asyncio
    async def test_drain_failure_keeps_outbox_pending_and_no_fake_key(self):
        user_id = uuid.uuid4()
        ticket = Ticket(
            id=uuid.uuid4(),
            user_id=user_id,
            draft_id=None,
            title="Laptop request",
            description="New hire",
            department="IT",
            status=TicketStatus.OUTBOX_PENDING,
            jira_key=None,
        )
        res_tickets = MagicMock()
        res_tickets.scalar_one_or_none.return_value = ticket
        res_empty = MagicMock()
        res_empty.scalar_one_or_none.return_value = None
        res_user = MagicMock()
        res_user.scalar_one_or_none.return_value = None

        session = AsyncMock()
        session.execute = AsyncMock(side_effect=[res_tickets, res_user, res_empty])
        session.commit = AsyncMock()

        sleep_delays = []

        async def fake_sleep(secs):
            sleep_delays.append(secs)

        with patch(
            "backend.worker.jira_outbox_worker.jira_service.create_issue",
            new_callable=AsyncMock,
            side_effect=RuntimeError("Jira down"),
        ), patch("backend.worker.jira_outbox_worker.asyncio.sleep", side_effect=fake_sleep):
            stats = await drain_jira_outbox(session, max_retries=3, base_delay=1.0)

        assert stats["succeeded"] == 0
        assert stats["failed"] == 1
        assert sleep_delays == [1.0, 2.0]  # exponential backoff
        assert ticket.status == TicketStatus.OUTBOX_PENDING
        assert ticket.jira_key is None
        session.commit.assert_not_called()
