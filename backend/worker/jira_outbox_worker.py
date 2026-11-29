"""
Jira Outbox Recovery Worker

Drains persisted `OUTBOX_PENDING` tickets from PostgreSQL and dispatches them
to Jira Cloud with exponential backoff. Eliminates orphaned or permanently stuck
outbox tickets when Jira experiences transient outages during `confirm_draft`.
"""

import asyncio
from datetime import datetime, timedelta, timezone
import json
import logging
from typing import Any, Dict, Optional

from sqlalchemy import select as sa_select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.models.action_draft import ActionDraft
from backend.models.audit import AuditLog
from backend.models.enums import (
    ActionDraftStatus,
    AuditCategory,
    TicketPriority,
    TicketStatus,
    TicketTaxonomy,
)
from backend.models.ticket import Ticket
from backend.models.user import User
from backend.services.integrations.jira_service import jira_service

logger = logging.getLogger(__name__)

# Grace window before reclaiming an uncommitted CONFIRMING draft whose request process
# may have crashed mid-Jira call (well past the 20s Jira HTTP timeout).
OUTBOX_CRASH_RECOVERY_AGE_SECONDS = 45


async def drain_jira_outbox(
    session: AsyncSession,
    max_retries: int = 3,
    base_delay: float = 1.0,
    batch_size: int = 25,
) -> Dict[str, Any]:
    """
    Queries tickets with `status == OUTBOX_PENDING` (row-locked via SKIP LOCKED),
    skips drafts still actively in-flight during synchronous `confirm_draft`,
    retries dispatch to Jira Cloud with exponential backoff, and commits each
    ticket + linked ActionDraft atomically per item.
    """
    stmt = (
        sa_select(Ticket)
        .where(Ticket.status == TicketStatus.OUTBOX_PENDING)
        .limit(batch_size)
        .with_for_update(skip_locked=True)
    )
    result = await session.execute(stmt)
    pending_tickets = list(result.scalars().all())

    stats: Dict[str, Any] = {
        "processed": len(pending_tickets),
        "succeeded": 0,
        "skipped_in_flight": 0,
        "failed": 0,
        "errors": [],
    }

    now = datetime.now(timezone.utc)

    for ticket in pending_tickets:
        linked_draft: Optional[ActionDraft] = None
        if ticket.draft_id:
            draft_stmt = (
                sa_select(ActionDraft)
                .where(ActionDraft.id == ticket.draft_id)
                .with_for_update(skip_locked=True)
            )
            draft_res = await session.execute(draft_stmt)
            linked_draft = draft_res.scalar_one_or_none()
            if linked_draft is not None:
                draft_payload = linked_draft.parsed_payload
                # Guard against racing a live in-flight confirm_draft() call unless it
                # exceeded the crash-recovery grace window.
                if (
                    not linked_draft.is_committed
                    and draft_payload.status == ActionDraftStatus.CONFIRMING
                ):
                    created_at = ticket.created_at
                    if created_at.tzinfo is None:
                        created_at = created_at.replace(tzinfo=timezone.utc)
                    if (now - created_at) < timedelta(seconds=OUTBOX_CRASH_RECOVERY_AGE_SECONDS):
                        stats["skipped_in_flight"] += 1
                        continue

        requester_name = "Cortex User"
        requester_email = "cortex@enterprise.local"
        user_res = await session.execute(sa_select(User).where(User.id == ticket.user_id))
        user = user_res.scalar_one_or_none()
        if user:
            requester_name = user.name
            requester_email = user.email

        taxonomy_tier = TicketTaxonomy.SERVICE_REQUEST
        priority = TicketPriority.MEDIUM
        domain_fields: Optional[Dict[str, Any]] = None
        project_key_override: Optional[str] = None

        if linked_draft is not None:
            draft_payload = linked_draft.parsed_payload
            taxonomy_tier = draft_payload.taxonomy_tier
            priority = draft_payload.priority
            domain_fields = draft_payload.domain_fields
            project_key_override = draft_payload.project_key

        jira_res: Optional[Dict[str, Any]] = None
        last_exc: Optional[Exception] = None
        if ticket.jira_key:
            raw_existing = ticket.jira_key.removeprefix("Jira-")
            jira_res = {
                "key": raw_existing,
                "url": f"{jira_service.base_url}/browse/{raw_existing}" if jira_service.base_url else None,
            }
        else:
            for attempt in range(max_retries):
                try:
                    jira_res = await jira_service.create_issue(
                        department=ticket.department,
                        title=ticket.title,
                        description=ticket.description,
                        requester_name=requester_name,
                        requester_email=requester_email,
                        taxonomy_tier=taxonomy_tier,
                        priority=priority,
                        domain_fields=domain_fields,
                        project_key_override=project_key_override,
                        ticket_id=str(ticket.id),
                    )
                    break
                except Exception as exc:
                    last_exc = exc
                    if attempt < max_retries - 1:
                        delay = base_delay * (2 ** attempt)
                        await asyncio.sleep(delay)

        if jira_res and jira_res.get("key"):
            raw_key = str(jira_res["key"])
            jira_key = f"Jira-{raw_key}" if not raw_key.startswith("Jira-") else raw_key
            jira_url = jira_res.get("url")

            ticket.status = TicketStatus.CREATED
            ticket.jira_key = jira_key
            session.add(ticket)

            if linked_draft is not None:
                dp = linked_draft.parsed_payload
                # Also complete crash-recovered CONFIRMING drafts so retries return idempotently
                linked_draft.is_committed = True
                dp.status = ActionDraftStatus.CONFIRMED
                dp.jira_key = jira_key
                dp.jira_url = jira_url
                linked_draft.set_payload(dp)
                session.add(linked_draft)

            audit_log = AuditLog(
                user_id=ticket.user_id,
                event_tag="JIRA_OUTBOX_DRAINED",
                category=AuditCategory.WORKFLOW,
                status_code=200,
                details=json.dumps({
                    "ticket_id": str(ticket.id),
                    "jira_key": jira_key,
                    "jira_url": jira_url,
                }),
                created_at=datetime.now(timezone.utc),
            )
            session.add(audit_log)
            await session.commit()
            stats["succeeded"] += 1
            logger.info("Outbox worker drained Ticket %s -> Jira %s", ticket.id, jira_key)
        else:
            stats["failed"] += 1
            err_msg = f"Ticket {ticket.id}: {last_exc or 'Missing Jira key in response'}"
            stats["errors"].append(err_msg)
            logger.warning("Outbox dispatch deferred for Ticket %s: %s", ticket.id, last_exc)

    return stats


async def run_jira_outbox_loop(interval_seconds: float = 60.0) -> None:
    """Periodic background loop draining Jira outbox tickets during app lifespan."""
    from backend.db.database import async_session

    while True:
        try:
            async with async_session() as session:
                await drain_jira_outbox(session)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug("Background Jira outbox sweep deferred: %s", exc)
        await asyncio.sleep(interval_seconds)
