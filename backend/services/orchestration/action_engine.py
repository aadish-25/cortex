from datetime import datetime, timedelta, timezone
import json
import logging
import re
from typing import Any, Dict, Optional, Tuple
import uuid

from sqlalchemy import select as sa_select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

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



async def _space_for(department: str) -> tuple[str, Optional[str], list]:
    """(Jira space, note, choices), worked out from the spaces Jira reports.

    When no space clearly is the department's, the space is left empty and `choices` lists Jira's
    real spaces, so the user picks one on the card instead of the ticket quietly landing in the
    default space. Only when Jira can't be asked does it fall back to the default space (and say so).
    """
    key, choices = await jira_service.space_for_department(department)
    if key:
        return key, None, []
    if choices:
        return "", (
            f"Cortex couldn't tell which Jira space is for the '{department}' department. "
            "Pick the space on the card before you confirm."
        ), choices
    default = jira_service.default_project_key
    return default, (
        f"No Jira space is known for the '{department}' department, so this draft is in the default "
        f"space {default}. Change the department on the card if it belongs elsewhere."
    ), []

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
            routing_note=payload.routing_note,
            space_choices=payload.space_choices,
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
        # Only a department the request states is a hint. The user's own department is a last
        # fallback: "raise a ticket for finance" from an engineer goes to Finance.
        guard_result = await action_guard.evaluate(
            query=request.query,
            department_hint=request.department,
            taxonomy_hint=request.taxonomy_tier,
        )

        if not guard_result.is_feasible:
            logger.info(
                "Action request rejected by anti-frivolous filter for user %s: %s",
                user.email,
                guard_result.refusal_reason,
            )
            raise ActionInfeasibleError(
                guard_result.refusal_reason or "Request lacks clear operational merit for ticketing."
            )

        target_dept = request.department or guard_result.department or user.department or "Engineering"
        target_project, routing_note, space_choices = await _space_for(target_dept)

        now = datetime.now(timezone.utc)
        expires_at = now + timedelta(minutes=ACTION_DRAFT_TTL_MINUTES)

        merged_domain = dict(guard_result.domain_fields or {})
        if request.domain_fields:
            merged_domain.update(request.domain_fields)

        final_priority = request.priority or guard_result.priority or TicketPriority.MEDIUM
        final_taxonomy = request.taxonomy_tier or guard_result.taxonomy_tier or TicketTaxonomy.SERVICE_REQUEST

        payload = ActionDraftPayload(
            department=target_dept,
            project_key=target_project,
            taxonomy_tier=final_taxonomy,
            title=guard_result.title or request.query[:80].strip(),
            description=guard_result.description or request.query,
            priority=final_priority,
            domain_fields=merged_domain,
            status=ActionDraftStatus.PENDING,
            feasibility_reason=guard_result.refusal_reason,
            routing_note=routing_note,
            space_choices=space_choices,
        )

        draft = ActionDraft(
            user_id=user.id,
            action_type="RAISE_TICKET",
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
            target_dept,
            target_project,
        )

        return self._to_response(draft)

    async def create_tool_draft(
        self,
        session: AsyncSession,
        user: User,
        tool_name: str,
        args: Dict[str, Any],
        title: str,
        description: str,
    ) -> ActionDraftResponse:
        """A draft for a write tool on an existing Jira issue (comment, status change). Nothing runs
        until the user confirms it; confirm_draft then calls the tool with exactly these arguments."""
        from backend.services.integrations.jira_tools import JIRA_TOOLS

        tool = JIRA_TOOLS.get(tool_name)
        if tool is None or tool.kind != "write" or tool.run is None:
            raise ActionError(f"'{tool_name}' is not a write tool that can be drafted.")
        tool.args(**args)  # validate now, not at confirm time
        project_key = str(args.get("issue_key") or "").split("-", 1)[0].upper()
        await jira_service.user_space(user)
        if not jira_service.can_read_project(user, project_key):
            raise DraftAccessDeniedError(f"You do not have permission to use Jira space {project_key}.")
        department = next((d.title() for d, k in jira_service.project_map.items() if k == project_key), project_key)
        now = datetime.now(timezone.utc)
        payload = ActionDraftPayload(
            department=department,
            project_key=project_key,
            title=title,
            description=description,
            domain_fields=dict(args),
            status=ActionDraftStatus.PENDING,
        )
        draft = ActionDraft(
            user_id=user.id,
            action_type=tool_name.upper(),
            payload=payload.model_dump_json(),
            expires_at=now + timedelta(minutes=ACTION_DRAFT_TTL_MINUTES),
            is_committed=False,
            created_at=now,
        )
        session.add(draft)
        session.add(AuditLog(
            user_id=user.id,
            event_tag="ACTION_DRAFT_CREATED",
            category=AuditCategory.WORKFLOW,
            status_code=201,
            details=json.dumps({"draft_id": str(draft.id), "action": tool_name, "project_key": project_key,
                                "issue_key": args.get("issue_key")}),
            created_at=now,
        ))
        await session.commit()
        await session.refresh(draft)
        return self._to_response(draft)

    async def _confirm_tool_draft(self, session: AsyncSession, user: User, draft: ActionDraft) -> ActionDraftResponse:
        """Runs a confirmed write tool once. A failure leaves the draft pending so the user can retry."""
        from backend.services.integrations.jira_tools import JIRA_TOOLS, JiraToolError

        payload = draft.parsed_payload
        tool = JIRA_TOOLS.get(draft.action_type.lower())
        if tool is None or tool.run is None:
            raise ActionError(f"Unknown action '{draft.action_type}'.")
        args = dict(payload.domain_fields)
        if "body" in tool.args.model_fields and payload.description.strip():
            args["body"] = payload.description  # the user may have edited the comment on the card
        try:
            result = await tool.run(tool.args(**{k: v for k, v in args.items() if k in tool.args.model_fields}), user)
        except JiraToolError as exc:
            raise ActionError(str(exc)) from exc
        now = datetime.now(timezone.utc)
        draft.is_committed = True
        payload.status = ActionDraftStatus.CONFIRMED
        payload.jira_key = result.get("issue_key")
        payload.jira_url = result.get("url")
        draft.set_payload(payload)
        session.add(draft)
        session.add(AuditLog(
            user_id=user.id,
            event_tag="ACTION_DRAFT_CONFIRMED",
            category=AuditCategory.WORKFLOW,
            status_code=200,
            details=json.dumps({"draft_id": str(draft.id), "action": tool.name, "issue_key": result.get("issue_key")}),
            created_at=now,
        ))
        await session.commit()
        await session.refresh(draft)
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
        project_key: Optional[str] = None,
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
            if draft.action_type == "RAISE_TICKET":
                # The space follows the department; before, the draft kept its old space.
                payload.project_key, payload.routing_note, payload.space_choices = await _space_for(payload.department)
        if project_key is not None and project_key.strip() and draft.action_type == "RAISE_TICKET":
            # The user picked a space on the card: only one Jira actually has (or one already offered).
            picked = project_key.strip().upper()
            known = {c["key"] for c in payload.space_choices} or {p["key"] for p in await jira_service.live_projects()}
            if known and picked not in known:
                raise ActionError(f"Jira has no space {picked}.")
            payload.project_key, payload.routing_note, payload.space_choices = picked, None, []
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
    ) -> Tuple[Optional[Ticket], ActionDraftResponse]:
        """
        Confirms an ActionDraft. A write-tool draft (comment, status change) runs its tool and
        returns no Ticket; a ticket draft follows the steps below. with row-level locking and two-phase commit:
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

        if draft.action_type != "RAISE_TICKET":
            if draft.is_committed:
                return None, self._to_response(draft)
            expires_at = draft.expires_at if draft.expires_at.tzinfo else draft.expires_at.replace(tzinfo=timezone.utc)
            if datetime.now(timezone.utc) > expires_at:
                raise DraftExpiredError(f"Action draft {draft_id} has expired. Please ask again.")
            return None, await self._confirm_tool_draft(session, user, draft)

        if not draft.is_committed and not payload_check.project_key:
            raise ActionError("Pick the Jira space for this ticket on the card first.")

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
                ticket_id=str(ticket.id),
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

        # 5. Finalize Ticket & Draft state atomically in PostgreSQL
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

        try:
            await session.commit()
        except IntegrityError:
            await session.rollback()
            # Outbox worker may have concurrently completed this ticket via crash recovery.
            existing_res = await session.execute(select(Ticket).where(Ticket.draft_id == draft_id))
            existing_ticket = existing_res.scalar_one_or_none()
            draft_res = await session.execute(select(ActionDraft).where(ActionDraft.id == draft_id))
            refreshed_draft = draft_res.scalar_one_or_none()
            if existing_ticket and refreshed_draft:
                return existing_ticket, self._to_response(refreshed_draft)
            raise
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
