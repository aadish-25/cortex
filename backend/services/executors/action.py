"""ACTION_WORKFLOW: prepares a ticket draft. Nothing is filed here: a draft only becomes a ticket
when the user presses Confirm on its card (human in the loop)."""
from typing import Any, List

from backend.models.chat import PlanTask
from backend.services.executors.base import EvidenceBook, ExecutorContext
from backend.services.orchestration.turn_trace import FailureReason


async def run(task: PlanTask, ctx: ExecutorContext) -> tuple[Any, List[str]]:
    upstream = ctx.upstream
    derived_ctx = " | ".join(upstream.summaries) if upstream.summaries else ""
    upstream_entities = upstream.model_dump(exclude={"raw_tasks"})
    domain_fields = None
    if derived_ctx or any([upstream.issue_numbers, upstream.pr_numbers, upstream.file_paths,
                           upstream.drive_file_ids, upstream.drive_file_names]):
        domain_fields = {"derived_context": derived_ctx, "upstream_entities": upstream_entities}
    try:
        from backend.models.action_draft import ActionDraftCreateRequest
        from backend.services.orchestration.action_engine import action_engine

        draft = await action_engine.create_draft(
            ctx.session, ctx.user, ActionDraftCreateRequest(
                query=task.query, department=task.department, domain_fields=domain_fields,
            )
        )
    except Exception as exc:
        ctx.trace.error("action.draft", "Ticket draft could not be created", reason=FailureReason.TOOL_ERROR, error=str(exc))
        return {
            "status": "ACTION_REFUSED",
            "action": task.query,
            "message": "Ticketing service is temporarily unavailable. Please retry in a few moments.",
        }, []
    ctx.trace.ok("action.draft", f"Draft ready in {draft.project_key}", department=draft.department)
    return {
        "status": "ACTION_DRAFT_PENDING",
        "action": task.query,
        "derived_context": derived_ctx,
        "upstream_entities": upstream_entities,
        "draft": draft.model_dump(mode="json"),
        "draft_id": str(draft.draft_id),
        "ttl_seconds_remaining": draft.ttl_seconds_remaining,
        "project_key": draft.project_key,
        "department": draft.department,
        "message": (
            f"Prepared official {draft.department} ticket draft for '{draft.title}' (Space: {draft.project_key}, TTL: 15 mins)."
            + (f" Note: {draft.routing_note}" if draft.routing_note else "")
        ),
    }, []


def render(output: Any, book: EvidenceBook) -> str:
    if not isinstance(output, dict):
        return ""
    if output.get("status") == "ACTION_DRAFT_PENDING":
        return output.get("message") or f"**Action Ready for Review:** {output.get('action')}"
    return f"**Action Notice:** {output.get('message')}"
