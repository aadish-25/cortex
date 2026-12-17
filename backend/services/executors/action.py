"""ACTION_WORKFLOW: prepares a ticket draft. Nothing is filed here: a draft only becomes a ticket
when the user presses Confirm on its card (human in the loop)."""
from typing import Any, List

from backend.models.chat import PlanTask
from backend.services.executors.base import CortexNote, EvidenceBook, ExecutorContext
from backend.services.orchestration.turn_trace import FailureReason


async def _draft_issue_write(task: PlanTask, ctx: ExecutorContext) -> tuple[Any, List[str]]:
    """A comment or status change on an existing Jira issue: a draft card; nothing runs until the
    user confirms it."""
    from backend.services.executors.jira import fill_args
    from backend.services.integrations.jira_tools import JiraToolError
    from backend.services.orchestration.action_engine import ActionError, action_engine

    name = task.tool_action.value
    try:
        args = await fill_args(name, task)
        if name == "jira_add_comment":
            title, description = f"Comment on {args.issue_key}", args.body
        else:
            title, description = f"Move {args.issue_key} to {args.to_status}", f"Change the status of {args.issue_key} to '{args.to_status}'."
        draft = await action_engine.create_tool_draft(ctx.session, ctx.user, name, args.model_dump(), title, description)
    except (JiraToolError, ActionError, ValueError) as exc:
        ctx.trace.warn("action.draft", "Jira change could not be drafted", reason=FailureReason.TOOL_ERROR, error=type(exc).__name__)
        return {"status": "ACTION_REFUSED", "action": task.query, "message": str(exc)}, []
    ctx.trace.ok("action.draft", f"Draft ready: {draft.title}")
    return {
        "status": "ACTION_DRAFT_PENDING",
        "action": task.query,
        "draft": draft.model_dump(mode="json"),
        "draft_id": str(draft.draft_id),
        "ttl_seconds_remaining": draft.ttl_seconds_remaining,
        "project_key": draft.project_key,
        "department": draft.department,
        "message": f"Prepared a Jira change for review: {draft.title}. It runs only when the user confirms the card.",
    }, []


async def run(task: PlanTask, ctx: ExecutorContext) -> tuple[Any, List[str]]:
    from backend.services.executors.jira import JIRA_ISSUE_WRITE_ACTIONS

    if task.tool_action in JIRA_ISSUE_WRITE_ACTIONS:
        return await _draft_issue_write(task, ctx)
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
    # A ticket draft or refusal is Cortex's own note. The title inside it came from the user's words,
    # so the note is escaped like any other text when the synthesis prompt is built.
    if output.get("status") == "ACTION_DRAFT_PENDING":
        return CortexNote(f"**Action Ready for Review:** {output.get('message') or output.get('action')}")
    return CortexNote(f"**Action Notice:** {output.get('message')}")
