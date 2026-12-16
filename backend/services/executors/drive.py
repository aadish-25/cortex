"""DRIVE_SEARCH: Google Drive files (list, search, read text).

Still custom code: Google's Drive MCP server needs OAuth user sign-in, and Cortex reads Drive with
an API key today. Moves to MCP once OAuth is set up (see README).
"""
import re
from typing import Any, List

from backend.models.chat import PlanTask, PlanTaskType, ToolAction
from backend.services.executors.base import Connector, ConnectorField, EvidenceBook, ExecutorContext, relevant_excerpt, render_status
from backend.services.orchestration.turn_trace import FailureReason
from backend.services.orchestration.web_search_service import escape_external_untrusted_content

_FILENAME_TOKEN_RE = re.compile(r"([\w\-.]+\.(?:docx|pdf|md|txt|gdoc|png|jpg|jpeg|webp|csv))", re.IGNORECASE)

# How much of an opened file synthesis sees: the parts that match the query, never just the start.
OPENED_FILE_EXCERPT_CHARS = 6000


def _drive_service():
    from backend.services.integrations.google_drive_service import google_drive_service
    return google_drive_service


async def _test_connection() -> tuple[bool, str]:
    svc = _drive_service()
    if not svc.is_configured:
        return False, "Google Drive is not set up (an API key or OAuth token is needed)."
    result = await svc.search_files(query="", page_size=1)
    if result.get("status") not in (None, "SUCCESS"):
        return False, "Google Drive returned an error; check the key and the folder id."
    return True, "Connected. The Drive folder can be listed."


CONNECTORS = (
    Connector(
        name="drive",
        label="Google Drive",
        route=PlanTaskType.DRIVE_SEARCH,
        description=(
            "route DRIVE_SEARCH: files in the connected Google Drive folder. tool_action drive_list (list files), "
            "drive_search (find files by name), or drive_read_file (open a file and read its text; put "
            "the file name in file_name when known). Use drive_read_file whenever the user asks what a "
            "file says, not only where it is."
        ),
        claims=lambda task: task.type == PlanTaskType.DRIVE_SEARCH,
        is_configured=lambda: _drive_service().is_configured,
        access=lambda user: _drive_service().authorize_access(user),
        fields=(
            ConnectorField("api_key", "API key", secret=True, required=True, env="GOOGLE_DRIVE_API_KEY",
                           help="Google API key with the Drive API turned on"),
            ConnectorField("root_folder_id", "Shared folder link", required=True, env="GOOGLE_DRIVE_ROOT_FOLDER_ID",
                           help="Paste the link of the Drive folder Cortex should search"),
            ConnectorField("oauth_token", "OAuth access token", secret=True, advanced=True,
                           help="Optional; used instead of the API key when set"),
        ),
        test=_test_connection,
    ),
)


async def run(task: PlanTask, ctx: ExecutorContext) -> tuple[Any, List[str]]:
    from backend.services.integrations.google_drive_service import google_drive_service

    allowed, reason = google_drive_service.authorize_access(ctx.user)
    if not allowed:
        ctx.trace.warn("drive", "Drive access denied for this user", reason=FailureReason.ACCESS_DENIED)
        return {"status": "ACCESS_DENIED", "message": reason}, []

    upstream = ctx.upstream
    q_raw = (task.query or "").strip()
    action = task.tool_action or (ToolAction.DRIVE_SEARCH if q_raw else ToolAction.DRIVE_LIST)

    if action == ToolAction.DRIVE_LIST:
        result = await google_drive_service.search_files(query="")
        files = result.get("files") or []
        ctx.trace.ok("drive.list", f"{len(files)} file(s)")
        return result, [f.get("webViewLink") for f in files if f.get("webViewLink")]

    # A file found by an earlier part ("open it") is read directly.
    if action == ToolAction.DRIVE_READ_FILE and upstream.drive_file_ids:
        file_id = upstream.drive_file_ids[0]
        name = upstream.drive_file_names[0] if upstream.drive_file_names else file_id
        read = await google_drive_service.read_file_text(file_id)
        ctx.trace.ok("drive.read", f"Read '{name}'")
        result = {
            "status": "SUCCESS",
            "query": q_raw or name,
            "files": [{"id": file_id, "name": name, "webViewLink": read.get("webViewLink", "")}],
            "opened_file": read,
        }
        return result, ([read["webViewLink"]] if read.get("webViewLink") else [])

    file_match = None if task.file_name else _FILENAME_TOKEN_RE.search(q_raw)
    if task.file_name:
        term = task.file_name
    elif file_match:
        term = file_match.group(1).strip()
    elif upstream.drive_file_names:
        term = upstream.drive_file_names[0]
    else:
        term = q_raw

    result = await google_drive_service.search_files(query=term)
    files = result.get("files") or []
    # No exact match: list the folder and match on name tokens.
    if not files and term:
        all_res = await google_drive_service.search_files(query="")
        all_files = all_res.get("files") or []
        tokens = [t for t in re.split(r"[\s_\-.]+", term.lower()) if len(t) > 2]
        matched = [f for f in all_files if any(t in (f.get("name") or "").lower() for t in tokens)] if tokens else []
        if matched:
            result, files = {**all_res, "files": matched, "total_count": len(matched)}, matched
        else:
            result = {**result, "available_files": [f.get("name") for f in all_files]}

    if action == ToolAction.DRIVE_READ_FILE and files and files[0].get("id"):
        result["opened_file"] = await google_drive_service.read_file_text(files[0]["id"])
    if result.get("status") not in (None, "SUCCESS"):
        ctx.trace.error("drive.search", "Drive returned an error", reason=FailureReason.TOOL_ERROR,
                        error=result.get("message"))
    else:
        ctx.trace.ok("drive.search", f"'{term}': {len(files)} file(s)", opened=bool(result.get("opened_file")))
    return result, [f.get("webViewLink") for f in files if f.get("webViewLink")]


def render(output: Any, book: EvidenceBook) -> str:
    status_text = render_status(output)
    if status_text is not None:
        return status_text
    if not isinstance(output, dict):
        return ""
    if output.get("files"):
        lines = [
            f"- [{escape_external_untrusted_content(f['name'])}]({f.get('webViewLink', '#')}) (Type: {f.get('mimeType', 'unknown')})"
            for f in output["files"]
        ]
        section = f"### Google Drive Search ({output.get('query')})\n" + "\n".join(lines)
        opened = output.get("opened_file")
        if isinstance(opened, dict):
            if opened.get("content"):
                name = escape_external_untrusted_content(str(opened.get("name") or opened.get("id") or ""))
                section += f"\n\n### Extracted Document Content: {name}\n{escape_external_untrusted_content(relevant_excerpt(str(opened['content']), str(output.get('query') or ''), OPENED_FILE_EXCERPT_CHARS))}"
            elif opened.get("message"):
                section += f"\n\n### File Access Notice\n{escape_external_untrusted_content(str(opened['message']))}"
        return section
    avail = output.get("available_files") or []
    note = ("\nAvailable files in Drive:\n" + "\n".join(f"- {escape_external_untrusted_content(str(n))}" for n in avail)) if avail else ""
    return (
        f"### Google Drive Search ({output.get('query')})\n"
        f"No file named '{output.get('query')}' was found in the connected Google Drive folder.{note}"
    )
