"""ADMIN_OPERATION: admin-only diagnostics: system health, audit logs, document index status and
reindex. The router turns this route into document search for anyone who is not an Admin, and
replanning can never add it: it only runs from an Admin's own words."""
from typing import Any, List

from backend.models.chat import PlanTask
from backend.services.executors.base import EvidenceBook, ExecutorContext, render_status
from backend.services.orchestration.turn_trace import FailureReason


async def run(task: PlanTask, ctx: ExecutorContext) -> tuple[Any, List[str]]:
    from backend.services.admin.admin_agent import admin_agent

    try:
        result = await admin_agent.execute_from_query(
            session=ctx.session, user=ctx.user, query=task.query, tool_action=task.tool_action
        )
    except Exception as exc:
        ctx.trace.error("admin.op", "Admin operation failed", reason=FailureReason.TOOL_ERROR, error=str(exc))
        return {"status": "ERROR", "message": "The admin operation failed."}, []
    ctx.trace.ok("admin.op", f"Ran {task.tool_action.value if task.tool_action else 'admin operation'}")
    return result, []


def render(output: Any, book: EvidenceBook) -> str:
    status_text = render_status(output)
    if status_text is not None:
        return status_text
    if isinstance(output, dict):
        return str(output.get("message") or "Administrative operation completed.")
    return str(output or "")
