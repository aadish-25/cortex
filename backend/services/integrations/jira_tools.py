"""Jira as a set of typed tools, one registry entry each.

    read  (run directly, read-only):        jira_list_projects, jira_search_issues, jira_get_issue
    write (only after the user confirms):   jira_create_issue, jira_add_comment, jira_transition_issue

A write never runs from the chat turn: the turn makes a draft card, and `run` is called only when the
user presses Confirm (action_engine.confirm_draft). jira_create_issue keeps Cortex's ticket flow
(department -> space, outbox), so its entry has no `run` here.

Every tool checks the user's Jira read permission for the project it touches (fail closed) and
reports failures as a typed kind (AUTH_FAILED, NOT_FOUND, RATE_LIMITED, ...) with a plain message;
raw Jira error bodies are logged, never shown.

The router reads the tool list from this registry (Jira connector description), so adding a tool here
needs no prompt edit.
"""
from dataclasses import dataclass
import logging
import re
from typing import Any, Awaitable, Callable, Dict, List, Literal, Optional, Type

from pydantic import BaseModel, ConfigDict, Field

from backend.models.enums import Role
from backend.services.integrations.jira_service import (
    JIRA_FAILURE_MESSAGES,
    JiraHTTPError,
    jira_service,
)

logger = logging.getLogger(__name__)

MAX_SEARCH_RESULTS = 50
_PAGE_SIZE = 25
_KEY_RE = re.compile(r"^[A-Z][A-Z0-9]{1,9}-\d+$")


class JiraToolError(Exception):
    def __init__(self, kind: str, message: Optional[str] = None):
        self.kind = kind
        super().__init__(message or JIRA_FAILURE_MESSAGES.get(kind, JIRA_FAILURE_MESSAGES["ERROR"]))


# ---------- arguments ----------

class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class NoArgs(_Args):
    pass


class SearchIssuesArgs(_Args):
    project: Optional[str] = Field(default=None, description="Project/space key, e.g. ENG")
    status: Optional[str] = Field(default=None, description="Status name, e.g. 'In Progress'")
    assignee: Optional[str] = Field(default=None, description="'me' for the current Jira account, or an account name")
    text: Optional[str] = Field(default=None, description="Words to look for in the summary or description")
    jql: Optional[str] = Field(default=None, description="Raw JQL, only when the user wrote JQL")
    max_results: int = Field(default=20, description="How many issues, 1 to 50")


class IssueKeyArgs(_Args):
    issue_key: str = Field(description="Issue key, e.g. ENG-12")


class CreateIssueArgs(_Args):
    department: Optional[str] = None
    title: str = ""
    description: str = ""


class AddCommentArgs(_Args):
    issue_key: str = Field(description="Issue key, e.g. ENG-12")
    body: str = Field(description="The comment text, as the user wants it posted")


class TransitionIssueArgs(_Args):
    issue_key: str = Field(description="Issue key, e.g. ENG-12")
    to_status: str = Field(description="Target status or transition name, e.g. 'Done'")


@dataclass(frozen=True)
class JiraTool:
    name: str
    kind: Literal["read", "write"]
    description: str
    args: Type[BaseModel]
    run: Optional[Callable[[Any, Any], Awaitable[Dict[str, Any]]]]


# ---------- helpers ----------

def _quote(value: str) -> str:
    return '"' + str(value).replace("\\", "\\\\").replace('"', '\\"') + '"'


def _clean_key(key: str) -> str:
    key = (key or "").strip().upper()
    if not _KEY_RE.match(key):
        raise JiraToolError("BAD_REQUEST", f"'{key or '(empty)'}' is not a Jira issue key like ENG-12.")
    return key


def _require_configured() -> None:
    if not jira_service.is_configured:
        raise JiraToolError("NOT_CONFIGURED")


async def _require_read(user: Any, project_key: str) -> None:
    await jira_service.user_space(user)
    if not jira_service.can_read_project(user, project_key):
        raise JiraToolError("FORBIDDEN", f"You do not have permission to use Jira space {project_key}.")


async def _call(method: str, path: str, **kw: Any) -> Any:
    try:
        return await jira_service._make_request(method, path, **kw)
    except JiraHTTPError as exc:
        raise JiraToolError(exc.kind) from exc
    except RuntimeError as exc:
        logger.warning("Jira call %s %s failed: %s", method, path, type(exc).__name__)
        raise JiraToolError("UNREACHABLE") from exc


async def _readable_projects(user: Any) -> Optional[List[str]]:
    """None = no restriction (admin); otherwise the spaces this user may read."""
    if getattr(user, "role", None) == Role.ADMIN:
        return None
    await jira_service.user_space(user)
    return sorted({k for k in jira_service.project_map.values() if jira_service.can_read_project(user, k)})


def build_jql(args: SearchIssuesArgs, readable: Optional[List[str]]) -> str:
    """JQL from structured filters (values quoted), restricted to the spaces the user may read."""
    order = "ORDER BY updated DESC"
    clauses: List[str] = []
    if args.jql and args.jql.strip():
        raw = args.jql.strip()
        m = re.search(r"\border\s+by\b", raw, re.IGNORECASE)
        if m:
            raw, order = raw[: m.start()].strip(), raw[m.start():].strip()
        if raw:
            clauses.append(f"({raw})")
    if args.project:
        clauses.append(f"project = {_quote(args.project.strip().upper())}")
    if args.status:
        clauses.append(f"status = {_quote(args.status.strip())}")
    if args.assignee:
        who = args.assignee.strip()
        clauses.append("assignee = currentUser()" if who.lower() in ("me", "myself", "currentuser()") else f"assignee = {_quote(who)}")
    if args.text:
        clauses.append(f"text ~ {_quote(args.text.strip())}")
    if readable is not None:
        if not readable:
            raise JiraToolError("FORBIDDEN", "You do not have permission to search any Jira space.")
        clauses.append("project in (" + ", ".join(_quote(k) for k in readable) + ")")
    return (" AND ".join(clauses) + " " if clauses else "") + order


def _adf(text: str) -> Dict[str, Any]:
    paragraphs = [p for p in (text or "").split("\n") if p.strip()] or [""]
    return {"type": "doc", "version": 1, "content": [
        {"type": "paragraph", "content": [{"type": "text", "text": p}] if p else []} for p in paragraphs
    ]}


# ---------- tools ----------

async def list_projects(args: NoArgs, user: Any) -> Dict[str, Any]:
    return await jira_service.list_spaces(user)


async def search_issues(args: SearchIssuesArgs, user: Any) -> Dict[str, Any]:
    _require_configured()
    jql = build_jql(args, await _readable_projects(user))
    want = max(1, min(int(args.max_results or 20), MAX_SEARCH_RESULTS))
    issues: List[Dict[str, Any]] = []
    token: Optional[str] = None
    while len(issues) < want:
        params: Dict[str, Any] = {"jql": jql, "fields": "summary,status,assignee,priority,updated", "maxResults": min(_PAGE_SIZE, want - len(issues))}
        if token:
            params["nextPageToken"] = token
        page = await _call("GET", "/rest/api/3/search/jql", params=params)
        for raw in page.get("issues") or []:
            f = raw.get("fields") or {}
            issues.append({
                "key": raw.get("key"),
                "summary": f.get("summary") or "",
                "status": (f.get("status") or {}).get("name"),
                "assignee": (f.get("assignee") or {}).get("displayName"),
                "priority": (f.get("priority") or {}).get("name"),
                "url": f"{jira_service.base_url}/browse/{raw.get('key')}",
            })
        token = page.get("nextPageToken")
        if not token or page.get("isLast") or not page.get("issues"):
            break
    return {"status": "SUCCESS", "jql": jql, "issues": issues[:want], "truncated": bool(token) and len(issues) >= want}


async def get_issue(args: IssueKeyArgs, user: Any) -> Dict[str, Any]:
    return await jira_service.get_issue_details(_clean_key(args.issue_key), user)


async def add_comment(args: AddCommentArgs, user: Any) -> Dict[str, Any]:
    _require_configured()
    key = _clean_key(args.issue_key)
    await _require_read(user, key.split("-", 1)[0])
    if not (args.body or "").strip():
        raise JiraToolError("BAD_REQUEST", "The comment is empty.")
    res = await _call("POST", f"/rest/api/3/issue/{key}/comment", json_data={"body": _adf(args.body)})
    return {"status": "SUCCESS", "issue_key": key, "comment_id": res.get("id"), "url": f"{jira_service.base_url}/browse/{key}"}


async def transition_issue(args: TransitionIssueArgs, user: Any) -> Dict[str, Any]:
    _require_configured()
    key = _clean_key(args.issue_key)
    await _require_read(user, key.split("-", 1)[0])
    available = (await _call("GET", f"/rest/api/3/issue/{key}/transitions")).get("transitions") or []
    target = (args.to_status or "").strip().lower()
    match = next((t for t in available if (t.get("name") or "").lower() == target
                  or ((t.get("to") or {}).get("name") or "").lower() == target), None)
    if match is None:
        names = ", ".join(sorted({(t.get("to") or {}).get("name") or t.get("name") or "" for t in available} - {""}))
        raise JiraToolError("NOT_FOUND", f"{key} cannot move to '{args.to_status}'. Possible: {names or 'none'}.")
    await _call("POST", f"/rest/api/3/issue/{key}/transitions", json_data={"transition": {"id": match.get("id")}})
    return {"status": "SUCCESS", "issue_key": key, "to_status": (match.get("to") or {}).get("name") or match.get("name"),
            "url": f"{jira_service.base_url}/browse/{key}"}


JIRA_TOOLS: Dict[str, JiraTool] = {t.name: t for t in (
    JiraTool("jira_list_projects", "read", "list the Jira spaces (projects) and which department files into which", NoArgs, list_projects),
    JiraTool("jira_search_issues", "read", "find issues by space, status, assignee or words (or JQL the user wrote)", SearchIssuesArgs, search_issues),
    JiraTool("jira_get_issue", "read", "read one issue by key (put it in jira_key)", IssueKeyArgs, get_issue),
    JiraTool("jira_create_issue", "write", "raise a new ticket (the normal ticket draft)", CreateIssueArgs, None),
    JiraTool("jira_add_comment", "write", "comment on an existing issue (key in jira_key)", AddCommentArgs, add_comment),
    JiraTool("jira_transition_issue", "write", "move an existing issue to another status (key in jira_key)", TransitionIssueArgs, transition_issue),
)}


def tools_for_prompt() -> str:
    """One line per tool for the router: reads on STRUCTURED_LOOKUP, writes on ACTION_WORKFLOW."""
    lines = []
    for t in JIRA_TOOLS.values():
        route = "STRUCTURED_LOOKUP" if t.kind == "read" else "ACTION_WORKFLOW (user confirms a draft first)"
        lines.append(f"    {t.name} [{route}]: {t.description}")
    return "\n".join(lines)
