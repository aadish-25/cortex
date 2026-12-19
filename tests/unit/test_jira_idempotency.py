"""
Regression tests for Issue 2: Jira issue creation idempotency across retries and crash recovery.

All tests must fail against pre-fix code (where create_issue sends POST /rest/api/3/issue
without a ticket UUID tag or pre-create JQL lookup) and pass after Fix 2.
"""
from datetime import datetime, timedelta, timezone
import json
from typing import Any, Dict, List
from unittest.mock import patch
import uuid

import httpx
import pytest
from sqlmodel import select

_REAL_ASYNC_CLIENT = httpx.AsyncClient

from backend.models.action_draft import ActionDraft, ActionDraftPayload
from backend.models.enums import (
    ActionDraftStatus,
    ClearanceLevel,
    Role,
    TicketPriority,
    TicketStatus,
    TicketTaxonomy,
)
from backend.models.ticket import Ticket
from backend.models.user import User
from backend.services.integrations.jira_service import JiraService
from backend.services.orchestration.action_engine import ActionEngine
from backend.worker.jira_outbox_worker import OUTBOX_CRASH_RECOVERY_AGE_SECONDS, drain_jira_outbox


class StatefulFakeJiraTransport:
    """In-process stateful HTTP transport modeling Jira REST v3 endpoints."""

    def __init__(self, fail_first_post_after_create: bool = False, reject_labels: bool = False) -> None:
        self.created_issues: List[Dict[str, Any]] = []
        self.post_calls = 0
        self.search_calls = 0
        self.fail_first_post_after_create = fail_first_post_after_create
        self.reject_labels = reject_labels
        self._seq = 400

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/rest/api/3/issue/createmeta":
            return httpx.Response(
                200,
                json={"projects": [{"issuetypes": [{"name": "Task"}, {"name": "Bug"}]}]},
            )

        if path in ("/rest/api/3/search/jql", "/rest/api/3/search"):
            self.search_calls += 1
            jql = request.url.params.get("jql", "")
            matched = []
            for issue in self.created_issues:
                labels = issue["fields"].get("labels", [])
                props_json = json.dumps(issue.get("properties", []))
                adf_json = json.dumps(issue["fields"].get("description", {}))
                haystack = " ".join(labels) + " " + props_json + " " + adf_json
                # Match quoted tokens from JQL
                tokens = [seg for seg in jql.split('"') if len(seg) >= 8]
                if any(tok in haystack for tok in tokens):
                    matched.append({
                        "id": issue["id"],
                        "key": issue["key"],
                        "fields": issue["fields"],
                    })
            return httpx.Response(200, json={"issues": matched})

        if path == "/rest/api/3/issue" and request.method == "POST":
            body = json.loads(request.content.decode("utf-8"))
            if self.reject_labels and "labels" in body.get("fields", {}):
                return httpx.Response(
                    400,
                    json={"errorMessages": [], "errors": {"labels": "Field 'labels' cannot be set."}},
                )

            self.post_calls += 1
            self._seq += 1
            key = f"ENG-{self._seq}"
            issue_record = {
                "id": str(50000 + self._seq),
                "key": key,
                "fields": body.get("fields", {}),
                "properties": body.get("properties", []),
            }
            self.created_issues.append(issue_record)

            if self.fail_first_post_after_create and self.post_calls == 1:
                raise httpx.ReadTimeout("Simulated response timeout after Jira persisted issue")

            return httpx.Response(201, json={"id": issue_record["id"], "key": key})

        return httpx.Response(404, json={"errorMessages": [f"Unexpected route {path}"]})

    def client_factory(self, *args, **kwargs):
        return _REAL_ASYNC_CLIENT(transport=httpx.MockTransport(self.handler))


@pytest.mark.asyncio
async def test_outbox_retry_after_post_timeout_creates_only_one_jira_issue(async_session_factory):
    """
    If POST /rest/api/3/issue creates ENG-401 on attempt 1 but the response drops before returning,
    attempt 2 must look up the ticket UUID in Jira and avoid creating ENG-402.
    """
    fake_jira = StatefulFakeJiraTransport(fail_first_post_after_create=True)
    real_jira_client = JiraService(
        base_url="https://fake-jira.atlassian.net",
        email="aadishpcs@gmail.com",
        token="live_test_token_not_mock",
    )

    user_id = uuid.uuid4()
    ticket_id = uuid.uuid4()

    async with async_session_factory() as session:
        user = User(
            id=user_id,
            name="Alice Eng",
            username=f"alice_j_{user_id.hex[:6]}",
            email=f"alice_j_{user_id.hex[:6]}@cortex.local",
            job_title="Engineer",
            hashed_password="hash",
            role=Role.EMPLOYEE,
            department="Engineering",
            clearance_level=ClearanceLevel.INTERNAL,
        )
        ticket = Ticket(
            id=ticket_id,
            user_id=user_id,
            draft_id=None,
            title="Laptop battery failure",
            description="Battery swollen on MacBook Pro.",
            department="Engineering",
            status=TicketStatus.OUTBOX_PENDING,
            jira_key=None,
        )
        session.add(user)
        await session.commit()
        session.add(ticket)
        await session.commit()

        try:
            with patch("backend.worker.jira_outbox_worker.jira_service", real_jira_client), \
                 patch("backend.services.integrations.jira_service.httpx.AsyncClient", side_effect=fake_jira.client_factory), \
                 patch("backend.worker.jira_outbox_worker.asyncio.sleep", return_value=None), \
                 patch("backend.services.integrations.jira_service.asyncio.sleep", return_value=None):
                stats = await drain_jira_outbox(session, max_retries=2, base_delay=0.0)

            assert stats["succeeded"] == 1
            assert len(fake_jira.created_issues) == 1, (
                f"Expected exactly 1 Jira issue across retry, found {len(fake_jira.created_issues)}: "
                f"{[i['key'] for i in fake_jira.created_issues]}"
            )
            assert fake_jira.search_calls >= 1
            refreshed = (await session.execute(select(Ticket).where(Ticket.id == ticket_id))).scalar_one()
            assert refreshed.status == TicketStatus.CREATED
            assert refreshed.jira_key == f"Jira-{fake_jira.created_issues[0]['key']}"
        finally:
            # A failed assert can leave the session mid-transaction; without this the cleanup fails
            # too, and the leftover OUTBOX_PENDING rows break the next run's drain.
            await session.rollback()
            row_t = (await session.execute(select(Ticket).where(Ticket.id == ticket_id))).scalar_one_or_none()
            if row_t is not None:
                await session.delete(row_t)
                await session.commit()
            row_u = (await session.execute(select(User).where(User.id == user_id))).scalar_one_or_none()
            if row_u is not None:
                await session.delete(row_u)
                await session.commit()


@pytest.mark.asyncio
async def test_confirm_draft_crash_then_outbox_recovery_creates_single_jira_issue(async_session_factory):
    """
    If confirm_draft succeeds in Jira (Phase 2) and crashes before committing to DB,
    reclaiming via drain_jira_outbox must find the existing Jira issue instead of creating a duplicate.
    """
    fake_jira = StatefulFakeJiraTransport(fail_first_post_after_create=False)
    real_jira_client = JiraService(
        base_url="https://fake-jira.atlassian.net",
        email="aadishpcs@gmail.com",
        token="live_test_token_not_mock",
    )

    user_id = uuid.uuid4()
    draft_id = uuid.uuid4()
    engine = ActionEngine()

    async with async_session_factory() as session:
        user = User(
            id=user_id,
            name="Bob Eng",
            username=f"bob_j_{user_id.hex[:6]}",
            email=f"bob_j_{user_id.hex[:6]}@cortex.local",
            job_title="Engineer",
            hashed_password="hash",
            role=Role.EMPLOYEE,
            department="Engineering",
            clearance_level=ClearanceLevel.INTERNAL,
        )
        draft = ActionDraft(
            id=draft_id,
            user_id=user_id,
            action_type="RAISE_TICKET",
            payload=ActionDraftPayload(
                department="Engineering",
                project_key="ENG",
                taxonomy_tier=TicketTaxonomy.SERVICE_REQUEST,
                title="Staging database access",
                description="Need read access to staging replica.",
                priority=TicketPriority.MEDIUM,
                status=ActionDraftStatus.PENDING,
            ).model_dump_json(),
            expires_at=datetime.now(timezone.utc) + timedelta(minutes=15),
            is_committed=False,
        )
        session.add(user)
        await session.commit()
        session.add(draft)
        await session.commit()

        try:
            orig_commit = session.commit
            commit_counter = [0]

            async def crash_on_phase2_commit():
                commit_counter[0] += 1
                if commit_counter[0] == 2:
                    raise RuntimeError("Simulated process crash right before Phase 2 DB commit")
                return await orig_commit()

            with patch("backend.services.orchestration.action_engine.jira_service", real_jira_client), \
                 patch("backend.services.integrations.jira_service.httpx.AsyncClient", side_effect=fake_jira.client_factory), \
                 patch.object(session, "commit", side_effect=crash_on_phase2_commit):
                with pytest.raises(RuntimeError, match="Phase 2 DB commit"):
                    await engine.confirm_draft(session, user, draft_id)

            await session.rollback()
            # Jira created 1 issue before crash, DB still has Phase 1 shell
            assert len(fake_jira.created_issues) == 1
            created_key = fake_jira.created_issues[0]["key"]

            # Age ticket past OUTBOX_CRASH_RECOVERY_AGE_SECONDS and run outbox recovery
            ticket = (await session.execute(select(Ticket).where(Ticket.draft_id == draft_id))).scalar_one()
            assert ticket.status == TicketStatus.OUTBOX_PENDING
            assert ticket.jira_key is None
            ticket_id = ticket.id  # read now: the drain's commit expires the row
            ticket.created_at = datetime.now(timezone.utc) - timedelta(seconds=OUTBOX_CRASH_RECOVERY_AGE_SECONDS + 15)
            session.add(ticket)
            await orig_commit()

            with patch("backend.worker.jira_outbox_worker.jira_service", real_jira_client), \
                 patch("backend.services.integrations.jira_service.httpx.AsyncClient", side_effect=fake_jira.client_factory):
                stats = await drain_jira_outbox(session)

            assert stats["succeeded"] == 1
            assert len(fake_jira.created_issues) == 1, (
                f"Crash recovery created duplicate Jira issues: {[i['key'] for i in fake_jira.created_issues]}"
            )
            refreshed_ticket = (await session.execute(select(Ticket).where(Ticket.id == ticket_id))).scalar_one()
            refreshed_draft = (await session.execute(select(ActionDraft).where(ActionDraft.id == draft_id))).scalar_one()
            assert refreshed_ticket.status == TicketStatus.CREATED
            assert refreshed_ticket.jira_key == f"Jira-{created_key}"
            assert refreshed_draft.is_committed is True
            assert refreshed_draft.parsed_payload.jira_key == f"Jira-{created_key}"
        finally:
            # A failed assert can leave the session mid-transaction; without this the cleanup fails
            # too, and the leftover OUTBOX_PENDING rows break the next run's drain.
            await session.rollback()
            row_t = (await session.execute(select(Ticket).where(Ticket.draft_id == draft_id))).scalar_one_or_none()
            if row_t is not None:
                await session.delete(row_t)
                await session.commit()
            row_d = (await session.execute(select(ActionDraft).where(ActionDraft.id == draft_id))).scalar_one_or_none()
            if row_d is not None:
                await session.delete(row_d)
                await session.commit()
            row_u = (await session.execute(select(User).where(User.id == user_id))).scalar_one_or_none()
            if row_u is not None:
                await session.delete(row_u)
                await session.commit()


@pytest.mark.asyncio
async def test_create_issue_recovers_when_project_screen_rejects_labels():
    """If Jira returns 400 rejecting labels, create_issue must strip labels and still succeed."""
    fake_jira = StatefulFakeJiraTransport(reject_labels=True)
    real_jira_client = JiraService(
        base_url="https://fake-jira.atlassian.net",
        email="aadishpcs@gmail.com",
        token="live_test_token_not_mock",
    )
    ticket_id = str(uuid.uuid4())
    with patch("backend.services.integrations.jira_service.httpx.AsyncClient", side_effect=fake_jira.client_factory):
        res = await real_jira_client.create_issue(
            department="Engineering",
            title="Monitor stand",
            description="Requesting dual monitor arm",
            requester_name="Alice",
            requester_email="aadishpcs@gmail.com",
            ticket_id=ticket_id,
        )
    assert res["key"] == "ENG-401"
    assert len(fake_jira.created_issues) == 1
