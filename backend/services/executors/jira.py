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


_JIRA_READ_ACTIONS = {ToolAction.JIRA_GET_ISSUE, ToolAction.JIRA_LIST_PROJECTS}


def is_jira_read(task: PlanTask) -> bool:
    return task.type == PlanTaskType.STRUCTURED_LOOKUP and (
        task.tool_action in _JIRA_READ_ACTIONS or (task.tool_action is None and bool(task.jira_key))
    )


def _space_facts(spaces: list) -> str:
    lines = []
    for sp in spaces:
        depts = ", ".join(sp.get("departments") or []) or "no department mapped"
        flags = [f for f, on in (("default space", sp.get("is_default")), ("you can read its tickets", sp.get("can_read"))) if on]
        lines.append(f"- {sp['key']} ({escape_external_untrusted_content(sp.get('name') or sp['key'])}): tickets for {depts}"
                     + (f"; {', '.join(flags)}" if flags else ""))
    return "\n".join(lines)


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
            "route STRUCTURED_LOOKUP with tool_action jira_get_issue to read one existing ticket (key in "
            "jira_key, e.g. ENG-12), or jira_list_projects to list the Jira spaces (projects) Cortex can use "
            "and which department files into which."
        ),
        claims=is_jira_read,
        is_configured=lambda: _jira_service().is_configured,
        access=_jira_access,
        facts=lambda user: (
            "Jira spaces Cortex files tickets into (from its department map; @jira can list them live):\n"
            + _space_facts([
                {**sp, "can_read": _jira_service().can_read_project(user, sp["key"])}
                for sp in _jira_service().configured_spaces()
            ])
            + "\nA new ticket goes to the space of the department it is for; a department with no space goes "
            "to the default space and the draft says so."
        ),
    ),
)


async def list_spaces(task: PlanTask, ctx: ExecutorContext) -> tuple[Any, List[str]]:
    result = await _jira_service().list_spaces(ctx.user)
    spaces = result.get("spaces") or []
    source = "live from Jira" if result.get("source") == "jira" else "from Cortex's configured department map (Jira did not answer)"
    ctx.trace.ok("jira.spaces", f"{len(spaces)} space(s) {source}")
    return {
        "status": "LOOKUP_RESOLVED",
        "message": f"Jira spaces Cortex can file tickets in ({len(spaces)}, {source}):\n{_space_facts(spaces)}",
        "data": result,
        "intent": "JIRA_SPACES",
        "records_count": len(spaces),
    }, []


async def read_issue(task: PlanTask, ctx: ExecutorContext) -> tuple[Any, List[str]]:
    from backend.services.integrations.jira_service import jira_service

    if task.tool_action == ToolAction.JIRA_LIST_PROJECTS:
        return await list_spaces(task, ctx)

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
