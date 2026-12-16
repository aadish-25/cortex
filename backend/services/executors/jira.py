"""Jira read (one existing ticket). Jira stays custom code, not MCP: its writes go through the
confirm-before-act draft card in action.py, never through a generic tool."""
import re
from typing import Any, List

from backend.models.chat import PlanTask, PlanTaskType, ToolAction
from backend.services.executors.base import Connector, ExecutorContext
from backend.services.orchestration.turn_trace import FailureReason
from backend.services.orchestration.web_search_service import escape_external_untrusted_content

# Only used when the router left jira_key empty: an unambiguous key like ENG-12 in the query.
_JIRA_KEY_RE = re.compile(r"\b([A-Z][A-Z0-9]{1,9}-\d+)\b", re.IGNORECASE)


def is_jira_read(task: PlanTask) -> bool:
    return task.type == PlanTaskType.STRUCTURED_LOOKUP and (
        task.tool_action == ToolAction.JIRA_GET_ISSUE or (task.tool_action is None and bool(task.jira_key))
    )


def _jira_service():
    from backend.services.integrations.jira_service import jira_service
    return jira_service


def _jira_access(user) -> tuple[bool, str]:
    # Per-ticket permissions are checked by jira_service on every read; this is the session gate.
    if user is None or getattr(user, "is_active", True) is False:
        return False, "Access denied: Active authenticated session required for Jira access."
    return True, "Authorized"


# Reading one existing ticket. Drafting a new ticket (ACTION_WORKFLOW) is Cortex's own ticket flow
# and needs no mention.
CONNECTORS = (
    Connector(
        name="jira",
        label="Jira",
        route=PlanTaskType.STRUCTURED_LOOKUP,
        description=(
            "read one existing Jira ticket: tool_action jira_get_issue, with the key in jira_key (ENG-12)."
        ),
        claims=is_jira_read,
        is_configured=lambda: _jira_service().is_configured,
        access=_jira_access,
    ),
)


async def read_issue(task: PlanTask, ctx: ExecutorContext) -> tuple[Any, List[str]]:
    from backend.services.integrations.jira_service import jira_service

    match = None if task.jira_key else _JIRA_KEY_RE.search(task.query or "")
    jira_key = (task.jira_key or (match.group(1) if match else (task.query or ""))).strip().upper()
    # The read permission check lives in jira_service and fails closed.
    details = await jira_service.get_issue_details(jira_key, ctx.user)
    if details.get("status") == "ACCESS_DENIED":
        ctx.trace.warn("jira.read", f"Access denied to {jira_key}", reason=FailureReason.ACCESS_DENIED)
        return {"status": "ACCESS_DENIED", "message": details.get("message", "Access denied.")}, []
    if details.get("status") != "SUCCESS":
        ctx.trace.error("jira.read", f"Could not fetch {jira_key}", reason=FailureReason.TOOL_ERROR,
                        error=details.get("message"))
        return {"status": "ERROR", "message": details.get("message", f"Could not fetch Jira ticket {jira_key}.")}, []
    safe_summary = escape_external_untrusted_content(details.get("summary") or "")
    safe_desc = escape_external_untrusted_content(details.get("description") or "")
    msg = f"Jira ticket {details['key']} ({details.get('issue_status', 'Unknown')}): {safe_summary}"
    if safe_desc:
        msg += f"\nDetails: {safe_desc}"
    ctx.trace.ok("jira.read", f"Fetched {details['key']}")
    return {
        "status": "LOOKUP_RESOLVED",
        "message": msg,
        "data": details,
        "intent": "JIRA_ISSUE",
        "records_count": 1,
    }, ([details["url"]] if details.get("url") else [])
