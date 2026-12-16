"""Jira read (one existing ticket). Jira stays custom code, not MCP: its writes go through the
confirm-before-act draft card in action.py, never through a generic tool."""
import re
from typing import Any, List

from backend.models.chat import PlanTask
from backend.services.executors.base import ExecutorContext
from backend.services.orchestration.turn_trace import FailureReason
from backend.services.orchestration.web_search_service import escape_external_untrusted_content

# Only used when the router left jira_key empty: an unambiguous key like ENG-12 in the query.
_JIRA_KEY_RE = re.compile(r"\b([A-Z][A-Z0-9]{1,9}-\d+)\b", re.IGNORECASE)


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
