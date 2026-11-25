from datetime import datetime, timedelta, timezone
import json
import logging
import re
from typing import Any, Dict, Optional, Tuple
import uuid

from sqlalchemy import select as sa_select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import col, or_, select

from backend.models.action_draft import (
    ActionDraft,
    ActionDraftCreateRequest,
    ActionDraftPayload,
    ActionDraftResponse,
)
from backend.models.audit import AuditLog
from backend.models.enums import (
    ActionDraftStatus,
    AuditCategory,
    Role,
    TicketPriority,
    TicketStatus,
    TicketTaxonomy,
)
from backend.models.ticket import Ticket
from backend.models.user import User
from backend.services.integrations.jira_service import jira_service
from backend.services.orchestration.action_guard import action_guard

logger = logging.getLogger(__name__)

# Strict 15-minute TTL per PRD Section 7.1
ACTION_DRAFT_TTL_MINUTES = 15


class ActionError(Exception):
    """Base exception for action engine errors."""
    pass


class ActionInfeasibleError(ActionError):
    """Raised when request fails feasibility guard (anti-frivolous filter)."""
    pass


class DraftExpiredError(ActionError):
    """Raised when action draft has exceeded its 15-minute TTL."""
    pass


class DraftNotFoundError(ActionError):
    """Raised when draft cannot be found."""
    pass


class DraftAccessDeniedError(ActionError):
    """Raised when user attempts to access or modify another tenant's draft."""
    pass


async def allocate_unique_ticket_key(session: AsyncSession, project_key: str, department: str) -> str:
    """
    Allocates the next unique sequential Jira ticket key (e.g. Jira-ENG-17, Jira-HRSD-12).
    Inspects existing tickets matching the project prefix and calculates max(numeric_suffix) + 1.
    """
    clean_prefix = (project_key or "ENG").strip().upper()
    stmt = select(Ticket.jira_key).where(
        Ticket.jira_key.isnot(None),
        or_(
            col(Ticket.jira_key).ilike(f"Jira-{clean_prefix}-%"),
            col(Ticket.jira_key).ilike(f"{clean_prefix}-%"),
        ),
    )
    result = await session.execute(stmt)
    keys = result.scalars().all()

    max_num = 15  # Baseline sequence counter
    for k in keys:
        if not k:
            continue
        m = re.search(r"(\d+)$", str(k).strip())
        if m:
            try:
                num = int(m.group(1))
                if num > max_num:
                    max_num = num
            except ValueError:
                pass
    next_num = max_num + 1
    return f"Jira-{clean_prefix}-{next_num}"


class ActionEngine:
    """
    15-Minute ActionDraft State Machine & Human-in-the-Loop Ticketing Engine.
    Coordinates:
      1. Action feasibility evaluation (Anti-frivolous filter)
      2. 15-minute expiring ActionDraft preparation
      3. Row-locked, two-phase confirmation with live Jira Cloud dispatch
      4. PostgreSQL Ticket record persistence and status transitions
    """

    def _calculate_ttl_remaining(self, expires_at: datetime) -> int:
        now = datetime.now(timezone.utc)
        # Handle timezone-naive dates safely
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=timezone.utc)
        remaining = int((expires_at - now).total_seconds())
        return max(0, remaining)

    def _to_response(self, draft: ActionDraft) -> ActionDraftResponse:
        payload = draft.parsed_payload
        ttl = self._calculate_ttl_remaining(draft.expires_at)
        status = payload.status

        # If time has elapsed and status is still PENDING, mark as EXPIRED
        if ttl == 0 and status == ActionDraftStatus.PENDING:
            status = ActionDraftStatus.EXPIRED

        return ActionDraftResponse(
            draft_id=draft.id,
            action_type=draft.action_type,
            user_id=draft.user_id,
            department=payload.department,
            project_key=payload.project_key,
            taxonomy_tier=payload.taxonomy_tier,
            title=payload.title,
            description=payload.description,
            priority=payload.priority,
            domain_fields=payload.domain_fields,
            status=status,
            is_committed=draft.is_committed,
            expires_at=draft.expires_at,
            created_at=draft.created_at,
            ttl_seconds_remaining=ttl,
            jira_key=payload.jira_key,
            jira_url=payload.jira_url,
        )

    async def create_draft(
        self,
        session: AsyncSession,
        user: User,
        request: ActionDraftCreateRequest,
    ) -> ActionDraftResponse:
        """
        Evaluates operational feasibility and creates a 15-minute expiring ActionDraft.
        Enforces strict taxonomy validation and auto-populates domain context.
        """
        feasibility = await action_guard.evaluate_feasibility(
            query=request.query,
            user_department=request.department or user.department,
            context=request.context,
        )

        if not feasibility.is_feasible:
            logger.info(
                "Action request rejected by anti-frivolous filter for user %s: %s",
                user.email,
                feasibility.rejection_reason,
            )
            raise ActionInfeasibleError(
                feasibility.rejection_reason or "Request lacks clear operational merit for ticketing."
            )

        target_dept = (
            request.department
            or feasibility.suggested_department
            or user.department
            or "Engineering"
        )
        target_project = jira_service.resolve_project_key(target_dept)

        now = datetime.now(timezone.utc)
        expires_at = now + timedelta(minutes=ACTION_DRAFT_TTL_MINUTES)

        title = request.title or feasibility.suggested_title or request.query[:80].strip()
        description = request.description or request.query

        payload = ActionDraftPayload(
            department=target_dept,
            project_key=target_project,
            taxonomy_tier=request.taxonomy_tier or feasibility.suggested_taxonomy,
            title=title,
            description=description,
            priority=request.priority or feasibility.suggested_priority,
            domain_fields=request.domain_fields or {},
            status=ActionDraftStatus.PENDING,
            feasibility_reason=feasibility.rejection_reason,
        )

        draft = ActionDraft(
            user_id=user.id,
            action_type=request.action_type,
            payload=payload.model_dump_json(),
            expires_at=expires_at,
            is_committed=False,
            created_at=now,
        )
        session.add(draft)

        # Log audit trail
        audit_log = AuditLog(
            user_id=user.id,
            event_tag="ACTION_DRAFT_CREATED",
            category=AuditCategory.WORKFLOW,
            status_code=201,
            details=json.dumps({
                "draft_id": str(draft.id),
                "department": target_dept,
                "project_key": target_project,
                "taxonomy": payload.taxonomy_tier.value,
            }),
            created_at=now,
        )
        session.add(audit_log)

        await session.commit()
        await session.refresh(draft)

        logger.info(
            "Created ActionDraft %s for user %s (dept=%s, project=%s)",
            draft.id,
            user.email,
            target_project,
            target_dept,
        )

        return self._to_response(draft)

    async def get_draft(
        self,
        session: AsyncSession,
        user: User,
        draft_id: uuid.UUID,
    ) -> ActionDraftResponse:
        """Retrieves an ActionDraft verifying tenant boundary."""
        stmt = select(ActionDraft).where(ActionDraft.id == draft_id)
        result = await session.execute(stmt)
        draft = result.scalar_one_or_none()

        if not draft:
            raise DraftNotFoundError(f"Action draft {draft_id} not found.")

        # Multi-tenant boundary check: Admin can inspect all, standard users only their own
        if draft.user_id != user.id and user.role != Role.ADMIN:
            raise DraftAccessDeniedError("Access denied: You cannot view action drafts created by another user.")

        return self._to_response(draft)

    async def update_draft(
        self,
        session: AsyncSession,
        user: User,
        draft_id: uuid.UUID,
        title: Optional[str] = None,
        description: Optional[str] = None,
        priority: Optional[TicketPriority] = None,
        department: Optional[str] = None,
        domain_fields: Optional[Dict[str, Any]] = None,
    ) -> ActionDraftResponse:
        """Updates fields of a pending ActionDraft before user commits it."""
        stmt = sa_select(ActionDraft).where(ActionDraft.id == draft_id).with_for_update()
        result = await session.execute(stmt)
        draft = result.scalar_one_or_none()

        if not draft:
            raise DraftNotFoundError(f"Action draft {draft_id} not found.")

        if draft.user_id != user.id and user.role != Role.ADMIN:
            raise DraftAccessDeniedError("Access denied: You cannot edit an action draft belonging to another user.")

        payload = draft.parsed_payload
        if draft.is_committed or payload.status == ActionDraftStatus.CONFIRMING:
            raise ActionError("Cannot edit a draft that has already been confirmed.")

        now = datetime.now(timezone.utc)
        expires_at = draft.expires_at
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=timezone.utc)
        if now > expires_at:
            raise DraftExpiredError(f"Action draft {draft_id} has expired.")

        if title is not None and title.strip():
            payload.title = title.strip()
        if description is not None:
            payload.description = description.strip()
        if priority is not None:
            payload.priority = priority
        if department is not None and department.strip():
            payload.department = department.strip()
        if domain_fields is not None:
            payload.domain_fields.update(domain_fields)

        draft.set_payload(payload)
        session.add(draft)
        await session.commit()
        await session.refresh(draft)

        return self._to_response(draft)

    async def confirm_draft(
        self,
        session: AsyncSession,
        user: User,
        draft_id: uuid.UUID,
    ) -> Tuple[Ticket, ActionDraftResponse]:
        """
        Confirms an ActionDraft with row-level locking and two-phase commit:
          - Locks draft row via SELECT ... FOR UPDATE to serialize concurrent confirms
          - Rejects double-confirm while status == CONFIRMING; returns existing Ticket if committed
          - Enforces strict 15-minute TTL (throws DraftExpiredError if expired)
          - Persists Ticket (OUTBOX_PENDING) and CONFIRMING draft before calling Jira so a crash
            never creates an orphaned external Jira issue without a local DB record
          - Updates Ticket and Draft atomically once Jira responds
        """
        stmt = sa_select(ActionDraft).where(ActionDraft.id == draft_id).with_for_update()
        result = await session.execute(stmt)
        draft = result.scalar_one_or_none()

        if not draft:
            raise DraftNotFoundError(f"Action draft {draft_id} not found.")

        if draft.user_id != user.id and user.role != Role.ADMIN:
            raise DraftAccessDeniedError("Access denied: You cannot confirm an action draft belonging to another user.")

        payload_check = draft.parsed_payload
        if payload_check.status == ActionDraftStatus.CONFIRMING:
            raise ActionError("Action draft is already being confirmed by a concurrent request. Please wait.")

        # 1. Idempotency Check: if already committed, return the existing ticket
        if draft.is_committed:
            ticket_stmt = select(Ticket).where(Ticket.draft_id == draft.id)
            ticket_res = await session.execute(ticket_stmt)
            existing_ticket = ticket_res.scalar_one_or_none()
            if existing_ticket:
                logger.info("Idempotent confirm: Draft %s already committed as Ticket %s", draft.id, existing_ticket.id)
                return existing_ticket, self._to_response(draft)

        # 2. 15-Minute Expiration Check
        now = datetime.now(timezone.utc)
        expires_at = draft.expires_at
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=timezone.utc)

        if now > expires_at:
            payload = draft.parsed_payload
            payload.status = ActionDraftStatus.EXPIRED
            draft.set_payload(payload)
            session.add(draft)
            await session.commit()
            logger.warning("Draft %s expired at %s (current time: %s)", draft.id, expires_at, now)
            raise DraftExpiredError(
                f"Action draft {draft_id} has expired (TTL 15 minutes exceeded). Please create a new draft."
            )

        # 3. Two-Phase Phase 1: Transition draft to CONFIRMING + persist Ticket shell (OUTBOX_PENDING)
        #    Committed BEFORE Jira I/O so concurrent requests fail fast and crashes never orphan Jira issues.
        payload = draft.parsed_payload
        payload.status = ActionDraftStatus.CONFIRMING
        draft.set_payload(payload)
        session.add(draft)

        ticket = Ticket(
            user_id=user.id,
            draft_id=draft.id,
            title=payload.title,
            description=payload.description,
            department=payload.department,
            status=TicketStatus.OUTBOX_PENDING,
            jira_key=None,
            created_at=now,
        )
        session.add(ticket)

        try:
            await session.commit()
        except IntegrityError:
            await session.rollback()
            # Concurrent transaction already created the Ticket for this draft_id
            existing_res = await session.execute(select(Ticket).where(Ticket.draft_id == draft_id))
            existing_ticket = existing_res.scalar_one_or_none()
            draft_res = await session.execute(select(ActionDraft).where(ActionDraft.id == draft_id))
            refreshed_draft = draft_res.scalar_one_or_none()
            if existing_ticket and refreshed_draft:
                if refreshed_draft.parsed_payload.status == ActionDraftStatus.CONFIRMING:
                    raise ActionError("Action draft is already being confirmed by a concurrent request. Please wait.")
                return existing_ticket, self._to_response(refreshed_draft)
            raise ActionError("Action draft confirmation conflicted with a concurrent request.")

        await session.refresh(ticket)
        await session.refresh(draft)

        # 4. Two-Phase Phase 2: Dispatch to Jira Cloud
        jira_url: Optional[str] = None
        jira_key: Optional[str] = None
        ticket_status = TicketStatus.CREATED
        try:
            jira_res = await jira_service.create_issue(
                department=payload.department,
                title=payload.title,
                description=payload.description,
                requester_name=user.name,
                requester_email=user.email,
                taxonomy_tier=payload.taxonomy_tier,
                priority=payload.priority,
                domain_fields=payload.domain_fields,
                project_key_override=payload.project_key,
            )
            raw_key = jira_res.get("key")
            jira_url = jira_res.get("url")
            jira_key = f"Jira-{raw_key}" if raw_key and not raw_key.startswith("Jira-") else raw_key
        except Exception as e:
            logger.warning(
                "Live Jira API dispatch unavailable or failed (%s). Ticket %s queued as OUTBOX_PENDING.",
                e,
                ticket.id,
            )
            jira_key = None
            jira_url = None
            ticket_status = TicketStatus.OUTBOX_PENDING

        # 5. Finalize Ticket & Draft state in PostgreSQL
        ticket.status = ticket_status
        ticket.jira_key = jira_key
        session.add(ticket)

        draft.is_committed = True
        payload.status = ActionDraftStatus.CONFIRMED
        payload.jira_key = jira_key
        payload.jira_url = jira_url
        draft.set_payload(payload)
        session.add(draft)

        audit_log = AuditLog(
            user_id=user.id,
            event_tag="ACTION_DRAFT_CONFIRMED",
            category=AuditCategory.WORKFLOW,
            status_code=201,
            details=json.dumps({
                "draft_id": str(draft.id),
                "ticket_id": str(ticket.id),
                "jira_key": jira_key,
                "status": ticket_status.value,
                "project_key": payload.project_key,
                "department": payload.department,
            }),
            created_at=now,
        )
        session.add(audit_log)

        await session.commit()
        await session.refresh(ticket)
        await session.refresh(draft)

        logger.info(
            "Confirmed ActionDraft %s -> Ticket %s (status=%s, Jira=%s)",
            draft.id,
            ticket.id,
            ticket_status.value,
            jira_key,
        )

        return ticket, self._to_response(draft)

    async def discard_draft(
        self,
        session: AsyncSession,
        user: User,
        draft_id: uuid.UUID,
    ) -> ActionDraftResponse:
        """Discards a pending ActionDraft."""
        stmt = sa_select(ActionDraft).where(ActionDraft.id == draft_id).with_for_update()
        result = await session.execute(stmt)
        draft = result.scalar_one_or_none()

        if not draft:
            raise DraftNotFoundError(f"Action draft {draft_id} not found.")

        if draft.user_id != user.id and user.role != Role.ADMIN:
            raise DraftAccessDeniedError("Access denied: You cannot discard an action draft belonging to another user.")

        payload = draft.parsed_payload
        if draft.is_committed or payload.status == ActionDraftStatus.CONFIRMING:
            raise ActionError("Cannot discard an action draft that has already been confirmed and committed.")

        payload.status = ActionDraftStatus.DISCARDED
        draft.set_payload(payload)
        session.add(draft)

        # Audit Trail Logging
        audit_log = AuditLog(
            user_id=user.id,
            event_tag="ACTION_DRAFT_DISCARDED",
            category=AuditCategory.WORKFLOW,
            status_code=200,
            details=json.dumps({"draft_id": str(draft.id)}),
            created_at=datetime.now(timezone.utc),
        )
        session.add(audit_log)

        await session.commit()
        await session.refresh(draft)

        logger.info("Discarded ActionDraft %s by user_id=%s", draft.id, user.id)
        return self._to_response(draft)


# Global singleton instance
action_engine = ActionEngine()
