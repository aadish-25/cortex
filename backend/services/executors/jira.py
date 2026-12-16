"""Jira: the read tools run here (route STRUCTURED_LOOKUP); the write tools become a draft card in
action.py and run only after the user confirms. The tools themselves are typed entries in
integrations/jira_tools.py; this module picks one, fills its arguments and renders the result.
Jira stays custom code, not MCP."""
import re
from typing import Any, List, Tuple

from backend.models.chat import PlanTask, PlanTaskType, ToolAction
from backend.services.executors.base import Connector, ConnectorField, ExecutorContext
from backend.services.integrations.jira_tools import JIRA_TOOLS, JiraToolError, tools_for_prompt
from backend.services.orchestration.turn_trace import FailureReason
from backend.services.orchestration.web_search_service import escape_external_untrusted_content

# Only used when the router left jira_key empty: an unambiguous key like ENG-12 in the query.
_JIRA_KEY_RE = re.compile(r"\b([A-Z][A-Z0-9]{1,9}-\d+)\b", re.IGNORECASE)


_JIRA_READ_ACTIONS = {ToolAction(n) for n, t in JIRA_TOOLS.items() if t.kind == "read"}
# Writes on an existing issue are Jira's own; raising a new ticket is Cortex's ticket flow (no mention).
JIRA_ISSUE_WRITE_ACTIONS = {ToolAction.JIRA_ADD_COMMENT, ToolAction.JIRA_TRANSITION_ISSUE}


def is_jira_read(task: PlanTask) -> bool:
    return task.type == PlanTaskType.STRUCTURED_LOOKUP and (
        task.tool_action in _JIRA_READ_ACTIONS or (task.tool_action is None and bool(task.jira_key))
    )


def is_jira_part(task: PlanTask) -> bool:
    return is_jira_read(task) or (task.type == PlanTaskType.ACTION_WORKFLOW and task.tool_action in JIRA_ISSUE_WRITE_ACTIONS)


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


async def _test_connection() -> Tuple[bool, str]:
    from backend.services.integrations.jira_service import JIRA_FAILURE_MESSAGES, JiraHTTPError

    svc = _jira_service()
    if not svc.is_configured:
        return False, JIRA_FAILURE_MESSAGES["NOT_CONFIGURED"]
    try:
        projects = await svc.list_projects()
    except JiraHTTPError as exc:
        return False, JIRA_FAILURE_MESSAGES[exc.kind]
    except Exception:
        return False, JIRA_FAILURE_MESSAGES["UNREACHABLE"]
    return True, f"Connected. The account can see {len(projects)} Jira space(s)."


CONNECTORS = (
    Connector(
        name="jira",
        label="Jira",
        route=PlanTaskType.STRUCTURED_LOOKUP,
        description=(
            "Jira tools (put the tool name in tool_action and an issue key in jira_key):\n"
            + tools_for_prompt()
        ),
        claims=is_jira_part,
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
        fields=(
            ConnectorField("base_url", "Jira site URL", required=True, kind="url", env="JIRA_BASE_URL",
                           help="e.g. https://your-team.atlassian.net"),
            ConnectorField("email", "Account email", required=True, env="JIRA_API_EMAIL"),
            ConnectorField("api_token", "API token", secret=True, required=True, env="JIRA_API_TOKEN",
                           help="Atlassian API token for that account"),
            ConnectorField("default_project", "Default space key", env="JIRA_DEFAULT_PROJECT_KEY",
                           help="Used when a department has no space"),
            ConnectorField("project_map", "Department to space map", kind="json",
                           help='JSON, e.g. {"finance": "FNA", "hr": "HRSD"}. Empty = built-in map.'),
        ),
        test=_test_connection,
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


async def fill_args(tool_name: str, task: PlanTask) -> Any:
    """The tool's typed arguments, filled from the part's query and typed ids by a small structured
    call (the router does not carry every tool's fields)."""
    from backend.services.orchestration.llm_service import llm_service

    tool = JIRA_TOOLS[tool_name]
    fields = tool.args.model_fields
    if not fields:
        return tool.args()
    known = {"issue_key": task.jira_key} if task.jira_key and "issue_key" in fields else {}
    parsed = await llm_service.generate_structured(
        prompt=(
            f"Fill the arguments of the Jira tool `{tool_name}` ({tool.description}) from this request.\n"
            "Use only what the request says; leave a field empty when it does not say it.\n"
            f"Request: {escape_external_untrusted_content(task.query or '')}\n"
            + (f"Known: {known}\n" if known else "")
        ),
        response_model=tool.args,
        role="helper",
        temperature=0.0,
    )
    if parsed is None:
        raise JiraToolError("BAD_REQUEST", "Could not work out the details for this Jira request.")
    return parsed.model_copy(update=known) if known else parsed


def _failure(exc: JiraToolError, ctx: ExecutorContext, step: str) -> tuple[Any, List[str]]:
    reason = FailureReason.ACCESS_DENIED if exc.kind == "FORBIDDEN" else FailureReason.TOOL_ERROR
    ctx.trace.warn(step, f"Jira: {exc.kind}", reason=reason)
    status = "ACCESS_DENIED" if exc.kind == "FORBIDDEN" else "TOOL_ERROR"
    return {"status": status, "message": str(exc), "kind": exc.kind}, []


async def search_issues(task: PlanTask, ctx: ExecutorContext) -> tuple[Any, List[str]]:
    try:
        args = await fill_args("jira_search_issues", task)
        result = await JIRA_TOOLS["jira_search_issues"].run(args, ctx.user)
    except JiraToolError as exc:
        return _failure(exc, ctx, "jira.search")
    issues = result["issues"]
    ctx.trace.ok("jira.search", f"{len(issues)} issue(s)")
    lines = [
        f"- {i['key']} [{i.get('status') or '?'}] {escape_external_untrusted_content(i.get('summary') or '')}"
        + (f" (assignee: {escape_external_untrusted_content(i['assignee'])})" if i.get("assignee") else "")
        for i in issues
    ]
    more = " More match; ask to narrow it down." if result.get("truncated") else ""
    return {
        "status": "LOOKUP_RESOLVED",
        "message": (f"Jira issues ({len(issues)}):\n" + "\n".join(lines) + more) if issues else "No Jira issues matched.",
        "data": result,
        "intent": "JIRA_SEARCH",
        "records_count": len(issues),
    }, [i["url"] for i in issues if i.get("url")]


async def read_issue(task: PlanTask, ctx: ExecutorContext) -> tuple[Any, List[str]]:
    from backend.services.integrations.jira_service import jira_service

    if task.tool_action == ToolAction.JIRA_LIST_PROJECTS:
        return await list_spaces(task, ctx)
    if task.tool_action == ToolAction.JIRA_SEARCH_ISSUES:
        return await search_issues(task, ctx)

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
