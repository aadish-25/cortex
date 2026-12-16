"""STRUCTURED_LOOKUP: the user's own records (leave balance, tickets, profile, department head)
through bounded parameterized SQL, or one existing Jira ticket (jira.py)."""
from typing import Any, List

from backend.models.chat import PlanTask, ToolAction
from backend.services.executors.jira import read_issue
from backend.services.executors.base import EvidenceBook, ExecutorContext, render_status
from backend.services.orchestration.sql_lookup_service import execute_sql_lookup
from backend.services.orchestration.turn_trace import FailureReason


async def run(task: PlanTask, ctx: ExecutorContext) -> tuple[Any, List[str]]:
    if task.tool_action == ToolAction.JIRA_GET_ISSUE or (task.tool_action is None and task.jira_key):
        return await read_issue(task, ctx)
    try:
        result = await execute_sql_lookup(
            session=ctx.session,
            user=ctx.user,
            query=task.query,
            tool_action=task.tool_action.value if task.tool_action else None,
            ticket_id=task.ticket_id,
            department=task.department,
        )
    except Exception as exc:
        ctx.trace.error("sql.lookup", "Record lookup failed", reason=FailureReason.TOOL_ERROR, error=str(exc))
        return {"status": "ERROR", "message": "Your records could not be read right now."}, []
    ctx.trace.ok("sql.lookup", f"{result.intent.value}: {result.records_count} record(s)")
    return {
        "status": "LOOKUP_RESOLVED",
        "message": result.message,
        "data": result.data,
        "intent": result.intent.value,
        "records_count": result.records_count,
    }, []


def render(output: Any, book: EvidenceBook) -> str:
    status_text = render_status(output)
    if status_text is not None:
        return status_text
    if isinstance(output, dict):
        return str(output.get("message", ""))
    return ""
