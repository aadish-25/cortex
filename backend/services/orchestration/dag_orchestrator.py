import asyncio
from dataclasses import dataclass, field
import logging
import re
import time
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

from qdrant_client import QdrantClient
from sqlalchemy.ext.asyncio import AsyncSession
from backend.db.database import async_session

from backend.models.chat import ChatMessage, ExecutionPlan, PlanTask, PlanTaskType, ToolAction, UpstreamContext
from backend.models.user import User
from backend.services.orchestration.query_planner import (
    plan_and_decompose_query,
    plan_followup_round,
    task_signature,
)
from backend.services.orchestration.sql_lookup_service import execute_sql_lookup
from backend.services.orchestration.web_search_service import (
    WebSearchResult,
    escape_external_untrusted_content,
    execute_web_search,
)
from backend.services.retrieval.crag_service import execute_crag_recovery
from backend.services.retrieval.reranker_service import ConfidenceLevel, ScoredChunk
from backend.services.retrieval.retrieval_service import SearchResult, internal_knowledge_search

logger = logging.getLogger(__name__)

# Argument parsers for when the planner chose the tool but left a typed field empty (for example a
# reflection task with the number only in its query). They only accept unambiguous forms: "#12" or "issue 12",
# never the first bare number (which picked 25 out of "aadish-25/cortex-testing issue #6").
_HASH_NUMBER_RE = re.compile(r"(?<![\w/])#(\d+)\b")
_ISSUE_WORD_NUMBER_RE = re.compile(r"\b(?:issue|pr|pull\s+request)\s+#?(\d+)\b", re.IGNORECASE)
_JIRA_KEY_RE_ANYCASE = re.compile(r"\b([A-Z][A-Z0-9]{1,9}-\d+)\b", re.IGNORECASE)
_REPO_PATH_RE = re.compile(
    r"((?:[\w\-.]+/)*[\w\-.]+\.(?:py|ts|js|jsx|tsx|json|go|rs|md|txt|sql|html|css|yaml|yml|sh|env))",
    re.IGNORECASE,
)
_FILENAME_TOKEN_RE = re.compile(r"([\w\-.]+\.(?:docx|pdf|md|txt|gdoc|png|jpg|jpeg|webp|csv))", re.IGNORECASE)


def _number_from_text(text: str) -> Optional[int]:
    match = _HASH_NUMBER_RE.search(text or "") or _ISSUE_WORD_NUMBER_RE.search(text or "")
    return int(match.group(1)) if match else None


@dataclass
class OrchestratorResponse:
    plan: ExecutionPlan
    final_response: str
    citations: List[str] = field(default_factory=list)
    citation_map: Dict[int, str] = field(default_factory=dict)  # F4: {1: "source string", ...}
    evidence_chunks: List[Dict[str, Any]] = field(default_factory=list)  # F8: [{anchor, chunk_id, citation, section}]
    action_draft: Optional[Dict[str, Any]] = None
    confidence: ConfidenceLevel = ConfidenceLevel.HIGH
    reranker_scores: List[float] = field(default_factory=list)
    top_reranker_score: Optional[float] = None
    reranker_model: Optional[str] = None
    dag_trace: Optional[Dict[str, Any]] = None


def extract_upstream_context(scoped_upstream_context: Dict[int, Any]) -> UpstreamContext:
    """
    Extracts structured typed entities (issue numbers, PR numbers, repo file paths,
    Drive file IDs/names, and text summaries) from declared upstream DAG dependencies.
    """
    ctx = UpstreamContext(raw_tasks=dict(scoped_upstream_context or {}))
    if not scoped_upstream_context:
        return ctx

    for dep_id in sorted(scoped_upstream_context.keys()):
        output = scoped_upstream_context[dep_id]
        if not output:
            continue

        if isinstance(output, SearchResult):
            if output.chunks:
                for chunk in output.chunks[:5]:
                    ctx.summaries.append(f"{chunk.citation}: {chunk.text}")
            elif output.fallback_message:
                ctx.summaries.append(output.fallback_message)

        elif isinstance(output, list):
            for item in output:
                if isinstance(item, WebSearchResult):
                    ctx.summaries.append(f"{item.title} ({item.url}): {item.snippet}")
                else:
                    ctx.summaries.append(str(item))

        elif isinstance(output, str):
            clean = output.strip()
            if clean:
                ctx.summaries.append(clean)

        elif isinstance(output, dict):
            # GitHub Issues
            for iss in output.get("issues") or []:
                if isinstance(iss, dict):
                    num = iss.get("number")
                    if isinstance(num, int) and num not in ctx.issue_numbers:
                        ctx.issue_numbers.append(num)
                    title = iss.get("title") or ""
                    body = iss.get("body") or ""
                    summary = f"GitHub Issue #{num}: {title}" if num else title
                    if body:
                        summary += f" — {body[:400]}"
                    if summary.strip():
                        ctx.summaries.append(summary)

            # GitHub Pull Requests
            for pr in output.get("pull_requests") or []:
                if isinstance(pr, dict):
                    num = pr.get("number")
                    if isinstance(num, int) and num not in ctx.pr_numbers:
                        ctx.pr_numbers.append(num)
                    title = pr.get("title") or ""
                    ctx.summaries.append(f"GitHub PR #{num}: {title}" if num else title)

            # GitHub Issue Comments / PR Diff metadata
            if isinstance(output.get("issue_number"), int) and output["issue_number"] not in ctx.issue_numbers:
                ctx.issue_numbers.append(output["issue_number"])
            if isinstance(output.get("pr_number"), int) and output["pr_number"] not in ctx.pr_numbers:
                ctx.pr_numbers.append(output["pr_number"])

            # GitHub Code Search / Repo Files / Single File Read
            for item in output.get("items") or []:
                if isinstance(item, dict) and item.get("path") and item["path"] not in ctx.file_paths:
                    ctx.file_paths.append(str(item["path"]))
            for repo_path in output.get("repo_files") or []:
                if repo_path and str(repo_path) not in ctx.file_paths:
                    ctx.file_paths.append(str(repo_path))
            if output.get("path") and output.get("content"):
                path_str = str(output["path"])
                if path_str not in ctx.file_paths:
                    ctx.file_paths.append(path_str)
                ctx.summaries.append(f"File `{path_str}`:\n{str(output['content'])[:1200]}")

            # Google Drive Files & Opened File
            for f in output.get("files") or []:
                if isinstance(f, dict):
                    if f.get("id") and str(f["id"]) not in ctx.drive_file_ids:
                        ctx.drive_file_ids.append(str(f["id"]))
                    if f.get("name") and str(f["name"]) not in ctx.drive_file_names:
                        ctx.drive_file_names.append(str(f["name"]))
                        ctx.summaries.append(f"Drive file `{f['name']}` (id={f.get('id', '')})")
            opened = output.get("opened_file")
            if isinstance(opened, dict):
                if opened.get("id") and str(opened["id"]) not in ctx.drive_file_ids:
                    ctx.drive_file_ids.append(str(opened["id"]))
                if opened.get("name") and str(opened["name"]) not in ctx.drive_file_names:
                    ctx.drive_file_names.append(str(opened["name"]))
                if opened.get("content"):
                    ctx.summaries.append(
                        f"Drive Document `{opened.get('name') or opened.get('id')}`:\n{str(opened['content'])[:1500]}"
                    )

            # Generic structured message / lookup payload fallback
            if output.get("message") and not (output.get("issues") or output.get("pull_requests") or output.get("files")):
                ctx.summaries.append(str(output["message"]))
            if output.get("data") is not None:
                ctx.summaries.append(f"Lookup Data: {output['data']}")

    return ctx


async def execute_task(
    task: PlanTask,
    client: QdrantClient,
    session: AsyncSession,
    user: User,
    scoped_upstream_context: Dict[int, Any],
    retrieval_top_k: int = 5,
    history: Optional[List[ChatMessage]] = None,
) -> tuple[Any, List[str]]:
    """
    Executes a single sub-task with strict context isolation (Decision D24).
    The task ONLY sees upstream context from tasks declared in its `depends_on`.
    Returns (output, citations).
    """
    logger.info("Executing Sub-Task %d [%s] (depends_on=%s)", task.id, task.type.value, task.depends_on)
    upstream_ctx = extract_upstream_context(scoped_upstream_context)

    # 1. Internal RAG Search
    if task.type == PlanTaskType.INTERNAL_RAG:
        result: SearchResult = await internal_knowledge_search(
            client=client,
            user=user,
            query=task.query,
            top_k=retrieval_top_k,
        )

        # One corrective pass (CRAG) per task when the first search is not confident. The task is
        # then settled whatever CRAG returns, so reflection never re-runs a search just because it
        # came back LOW (that loop made unanswerable questions the most expensive ones).
        if result.confidence in (ConfidenceLevel.FUZZY, ConfidenceLevel.LOW):
            initial = result
            crag_t0 = time.perf_counter()
            recovered = await execute_crag_recovery(
                client=client,
                session=session,
                user=user,
                original_query=task.query,
                top_k=5,
            )
            # A failed corrective pass must not discard usable FUZZY chunks from the first search.
            if initial.confidence == ConfidenceLevel.FUZZY and initial.chunks and recovered.confidence == ConfidenceLevel.LOW:
                if recovered.fallback_message:
                    initial.fallback_message = recovered.fallback_message
                initial.rerank_latency_ms = round(initial.rerank_latency_ms + recovered.rerank_latency_ms, 2)
                result = initial
            else:
                recovered.rerank_latency_ms = round(initial.rerank_latency_ms + recovered.rerank_latency_ms, 2)
                result = recovered
            result.crag_latency_ms = round((time.perf_counter() - crag_t0) * 1000.0, 2)
            result.crag_attempted = True

        citations = [c.citation for c in result.chunks if c.citation]
        return result, citations

    # 2. External Web Search
    elif task.type == PlanTaskType.EXTERNAL_WEB:
        web_results: List[WebSearchResult] = await execute_web_search(
            query=task.query,
            max_results=3,
            user_id=user.id,
            session=session,
        )
        # F2 Fix: empty list means search was unavailable — return structured unavailable dict
        if not web_results:
            return {
                "status": "SEARCH_UNAVAILABLE",
                "query": task.query,
                "message": "External search is currently unavailable. No external sources were consulted.",
            }, []
        citations = [r.url for r in web_results]
        return web_results, citations

    # 3. Direct Chat / General Chit-Chat / Assistant Capabilities / Personal Preferences
    elif task.type == PlanTaskType.DIRECT_CHAT:
        if task.needs_clarification and task.clarification_question:
            return (
                f"DIRECT_CHAT_CONTEXT:\n"
                f"Clarification Request: {task.clarification_question}\n"
                "Ask the user this clarification question directly and concisely."
            ), []
        from backend.services.integrations.github_service import github_service
        from backend.services.integrations.google_drive_service import google_drive_service
        capabilities = ["- Search and cite internal company documents scoped to the user's department and clearance."]
        if google_drive_service.authorize_access(user)[0]:
            capabilities.append(
                "- List, search, and read text from Google Drive files (Google Docs, PDF, DOCX, Markdown, TXT). "
                "Images cannot be viewed, only linked."
            )
        if github_service.authorize_access(user)[0]:
            capabilities.append("- Inspect GitHub issues, pull requests, commits, and repository code.")
        capabilities.append("- Look up the user's leave balance, tickets, and profile, and draft Jira tickets for approval.")
        capabilities.append("- Remember personal preferences in the user's Memories.")
        return (
            "DIRECT_CHAT_CONTEXT:\n"
            "Cortex can do the following for this user:\n"
            + "\n".join(capabilities)
            + "\nAnswer the user's message naturally and briefly."
        ), []

    # 4. Structured SQL / Ticket Lookup (Phase 4.1 Bounded Parameterized Queries + Jira Read)
    elif task.type == PlanTaskType.STRUCTURED_LOOKUP:
        # Case-insensitive only when the planner already said this is a Jira lookup
        if task.tool_action == ToolAction.JIRA_GET_ISSUE or (task.tool_action is None and task.jira_key):
            # The planner chose a Jira read; the key comes from its typed field, or is parsed from
            # the task query only when the planner left the field empty.
            jira_key_match = None if task.jira_key else _JIRA_KEY_RE_ANYCASE.search(task.query or "")
            from backend.services.integrations.jira_service import jira_service
            jira_key = (task.jira_key or (jira_key_match.group(1) if jira_key_match else (task.query or ""))).strip().upper()
            # The read permission check lives in jira_service and fails closed.
            details = await jira_service.get_issue_details(jira_key, user)
            if details.get("status") == "ACCESS_DENIED":
                return {"status": "ACCESS_DENIED", "message": details.get("message", "Access denied.")}, []
            if details.get("status") != "SUCCESS":
                return {
                    "status": "ERROR",
                    "message": details.get("message", f"Could not fetch Jira ticket {jira_key}."),
                }, []
            safe_summary = escape_external_untrusted_content(details.get("summary") or "")
            safe_desc = escape_external_untrusted_content(details.get("description") or "")
            msg = f"Jira ticket {details['key']} ({details.get('issue_status', 'Unknown')}): {safe_summary}"
            if safe_desc:
                msg += f"\nDetails: {safe_desc}"
            citations = [details["url"]] if details.get("url") else []
            return {
                "status": "LOOKUP_RESOLVED",
                "message": msg,
                "data": details,
                "intent": "JIRA_ISSUE",
                "records_count": 1,
            }, citations

        lookup_result = await execute_sql_lookup(
            session=session,
            user=user,
            query=task.query,
            tool_action=task.tool_action.value if task.tool_action else None,
            ticket_id=task.ticket_id,
            department=task.department,
        )
        return {
            "status": "LOOKUP_RESOLVED",
            "message": lookup_result.message,
            "data": lookup_result.data,
            "intent": lookup_result.intent.value,
            "records_count": lookup_result.records_count,
        }, []

    # 5. Action Workflow (Phase 4.2 HITL ActionDraft Engine)
    elif task.type == PlanTaskType.ACTION_WORKFLOW:
        # Strictly consumes ONLY its declared upstream dependencies via typed UpstreamContext
        derived_ctx = " | ".join(upstream_ctx.summaries) if upstream_ctx.summaries else ""
        upstream_entities = upstream_ctx.model_dump(exclude={"raw_tasks"})
        domain_fields: Optional[Dict[str, Any]] = None
        if derived_ctx or any(
            [
                upstream_ctx.issue_numbers,
                upstream_ctx.pr_numbers,
                upstream_ctx.file_paths,
                upstream_ctx.drive_file_ids,
                upstream_ctx.drive_file_names,
            ]
        ):
            domain_fields = {
                "derived_context": derived_ctx,
                "upstream_entities": upstream_entities,
            }
        try:
            from backend.services.orchestration.action_engine import action_engine
            from backend.models.action_draft import ActionDraftCreateRequest
            req = ActionDraftCreateRequest(
                query=task.query,
                domain_fields=domain_fields,
            )
            draft_resp = await action_engine.create_draft(session, user, req)
            return {
                "status": "ACTION_DRAFT_PENDING",
                "action": task.query,
                "derived_context": derived_ctx,
                "upstream_entities": upstream_entities,
                "draft": draft_resp.model_dump(mode="json"),
                "draft_id": str(draft_resp.draft_id),
                "ttl_seconds_remaining": draft_resp.ttl_seconds_remaining,
                "project_key": draft_resp.project_key,
                "department": draft_resp.department,
                "message": f"Prepared official {draft_resp.department} ticket draft for '{draft_resp.title}' (Space: {draft_resp.project_key}, TTL: 15 mins).",
            }, []
        except Exception as exc:
            logger.warning("ActionEngine draft creation rejected or failed: %s", exc)
            return {
                "status": "ACTION_REFUSED",
                "action": task.query,
                "derived_context": derived_ctx,
                "upstream_entities": upstream_entities,
                "message": "Ticketing service is temporarily unavailable. Please retry in a few moments.",
            }, []

    # 6. GitHub Codebase & Issue Discovery (Phase 6.2 MCP)
    # Dispatch on the planner's `task.tool_action`.
    elif task.type == PlanTaskType.GITHUB_SEARCH:
        from backend.services.integrations.github_service import github_service
        allowed, auth_reason = github_service.authorize_access(user)
        if not allowed:
            logger.warning("GitHub connector RBAC denied for user=%s: %s", getattr(user, "username", "?"), auth_reason)
            return {
                "status": "ACCESS_DENIED",
                "message": auth_reason,
            }, []
        # The planner always picks the sub-action; a missing one means a plain code search.
        action = task.tool_action or ToolAction.GITHUB_SEARCH_CODE

        if action == ToolAction.GITHUB_LIST_PRS:
            gh_result = await github_service.list_pull_requests()
            citations = [pr.get("html_url") for pr in gh_result.get("pull_requests", []) if pr.get("html_url")]
        elif action == ToolAction.GITHUB_GET_ISSUE:
            issue_num = task.issue_number or _number_from_text(task.query)
            if issue_num:
                gh_result = await github_service.get_issue(issue_number=issue_num)
            elif upstream_ctx.issue_numbers:
                gh_result = await github_service.get_issue(issue_number=upstream_ctx.issue_numbers[0])
            else:
                gh_result = await github_service.list_issues(per_page=10)
            citations = [iss.get("html_url") for iss in gh_result.get("issues", []) if iss.get("html_url")]
        elif action in (ToolAction.GITHUB_LIST_ISSUES, ToolAction.GITHUB_ISSUES_WITH_FILES):
            gh_result = await github_service.list_issues(per_page=10)
            citations = [iss.get("html_url") for iss in gh_result.get("issues", []) if iss.get("html_url")]
            if action == ToolAction.GITHUB_ISSUES_WITH_FILES:
                repo_files = await github_service.list_repo_files()
                if repo_files:
                    gh_result["repo_files"] = repo_files
        elif action == ToolAction.GITHUB_READ_FILE:
            raw_path = task.query.strip()
            path_match = None if task.file_path else _REPO_PATH_RE.search(raw_path)
            clean_path = task.file_path or (path_match.group(1) if path_match else raw_path)

            # Prefer structured upstream file_paths before scanning chat history
            if ("." not in clean_path or "/" not in clean_path) and upstream_ctx.file_paths:
                clean_path = upstream_ctx.file_paths[0]
            elif ("." not in clean_path or "/" not in clean_path) and history:
                recent_history_text = " ".join(m.content for m in history[-4:])
                hist_matches = [p for p in _REPO_PATH_RE.findall(recent_history_text) if "/" in p]
                if hist_matches:
                    clean_path = sorted(hist_matches, key=lambda p: ("/" in p, len(p)), reverse=True)[0]

            gh_result = await github_service.get_file_contents(path=clean_path)
            citations = [gh_result["html_url"]] if gh_result.get("html_url") else []
        elif action == ToolAction.GITHUB_COMMIT_HISTORY:
            gh_result = await github_service.get_commit_history(limit=10)
            citations = [f"https://github.com/{gh_result.get('repository')}/commit/{c.get('sha')}" for c in gh_result.get("commits", []) if c.get("sha")]
        elif action == ToolAction.GITHUB_ISSUE_COMMENTS:
            issue_num = task.issue_number or _number_from_text(task.query)
            if issue_num:
                pass
            elif upstream_ctx.issue_numbers:
                issue_num = upstream_ctx.issue_numbers[0]
            else:
                return {
                    "status": "INVALID_QUERY",
                    "message": "Please specify an issue number (for example, #12) to inspect its comments.",
                }, []
            gh_result = await github_service.get_issue_comments(issue_number=issue_num)
            citations = [f"https://github.com/{gh_result.get('repository')}/issues/{issue_num}"]
        elif action == ToolAction.GITHUB_PR_DIFF:
            pr_num = task.pr_number or _number_from_text(task.query)
            if pr_num:
                pass
            elif upstream_ctx.pr_numbers:
                pr_num = upstream_ctx.pr_numbers[0]
            else:
                return {
                    "status": "INVALID_QUERY",
                    "message": "Please specify a pull request number (for example, #12) to inspect its diff.",
                }, []
            gh_result = await github_service.get_pr_diff(pr_number=pr_num)
            citations = [f"https://github.com/{gh_result.get('repository')}/pull/{pr_num}"]
        elif action == ToolAction.GITHUB_WORKFLOW_STATUS:
            gh_result = await github_service.get_workflow_status()
            citations = [f"https://github.com/{gh_result.get('repository')}/actions"]
        else:
            search_query = task.query
            if not search_query.strip() and upstream_ctx.summaries:
                search_query = upstream_ctx.summaries[0][:120]
            elif upstream_ctx.issue_numbers and f"#{upstream_ctx.issue_numbers[0]}" not in search_query and len(search_query.split()) <= 4:
                search_query = f"{search_query} #{upstream_ctx.issue_numbers[0]}"
            gh_result = await github_service.search_code(query=search_query)
            citations = [item.get("html_url") for item in gh_result.get("items", []) if item.get("html_url")]
        return gh_result, citations

    # 7. Privileged administrative operations (strictly Admin-only)
    elif task.type == PlanTaskType.ADMIN_OPERATION:
        from backend.services.admin.admin_agent import admin_agent
        return await admin_agent.execute_from_query(
            session=session,
            user=user,
            query=task.query,
            tool_action=task.tool_action,
        ), []

    # 8. Google Drive Shared Documents Discovery & Content Extraction (Phase 6.2 MCP)
    # Dispatch on the planner's `task.tool_action` ('drive_list', 'drive_search', 'drive_read_file').
    elif task.type == PlanTaskType.DRIVE_SEARCH:
        from backend.services.integrations.google_drive_service import google_drive_service
        allowed, auth_reason = google_drive_service.authorize_access(user)
        if not allowed:
            logger.warning("Drive connector RBAC denied for user=%s: %s", getattr(user, "username", "?"), auth_reason)
            return {
                "status": "ACCESS_DENIED",
                "message": auth_reason,
            }, []
        q_raw = (task.query or "").strip()
        action = task.tool_action

        if action is None:
            # The planner always picks the sub-action; a missing one means a search (or a listing).
            action = ToolAction.DRIVE_SEARCH if q_raw else ToolAction.DRIVE_LIST

        if action == ToolAction.DRIVE_LIST:
            drive_result = await google_drive_service.search_files(query="")
            files = drive_result.get("files") or []
            citations = [f.get("webViewLink") for f in files if f.get("webViewLink")]
            return drive_result, citations

        # If upstream task already discovered Drive file IDs and this is a read step, read directly
        if action == ToolAction.DRIVE_READ_FILE and upstream_ctx.drive_file_ids:
            upstream_id = upstream_ctx.drive_file_ids[0]
            upstream_name = upstream_ctx.drive_file_names[0] if upstream_ctx.drive_file_names else upstream_id
            read_res = await google_drive_service.read_file_text(upstream_id)
            drive_result = {
                "status": "SUCCESS",
                "query": q_raw or upstream_name,
                "files": [
                    {
                        "id": upstream_id,
                        "name": upstream_name,
                        "webViewLink": read_res.get("webViewLink", ""),
                    }
                ],
                "opened_file": read_res,
            }
            citations = [read_res["webViewLink"]] if read_res.get("webViewLink") else []
            return drive_result, citations

        # For drive_search / drive_read_file, extract exact filename token if present in query or upstream
        file_match = None if task.file_name else _FILENAME_TOKEN_RE.search(q_raw)
        if task.file_name:
            search_term = task.file_name
        elif file_match:
            search_term = file_match.group(1).strip()
        elif upstream_ctx.drive_file_names:
            search_term = upstream_ctx.drive_file_names[0]
        elif not q_raw and upstream_ctx.summaries:
            search_term = upstream_ctx.summaries[0][:100]
        else:
            search_term = q_raw

        drive_result = await google_drive_service.search_files(query=search_term)
        files = drive_result.get("files") or []

        # If exact name search returned nothing, list folder and match against available filenames
        if not files and search_term:
            all_res = await google_drive_service.search_files(query="")
            all_files = all_res.get("files") or []
            tokens = [t for t in re.split(r"[\s_\-\.]+", search_term.lower()) if len(t) > 2]
            matched = [
                f for f in all_files
                if any(t in (f.get("name") or "").lower() for t in tokens)
            ] if tokens else []
            if matched:
                drive_result = {**all_res, "files": matched, "total_count": len(matched)}
                files = matched
            else:
                drive_result = {**drive_result, "available_files": [f.get("name") for f in all_files]}

        if action == ToolAction.DRIVE_READ_FILE and files:
            target_file = files[0]
            file_id = target_file.get("id")
            if file_id:
                read_res = await google_drive_service.read_file_text(file_id)
                drive_result["opened_file"] = read_res

        citations = [f.get("webViewLink") for f in files if f.get("webViewLink")]
        return drive_result, citations

    return None, []


def synthesis_join_node(
    plan: ExecutionPlan,
    task_outputs: Dict[int, Any],
    all_citations: List[str],
) -> tuple[str, Dict[int, str], List[Dict[str, Any]]]:
    """
    Synthesis Join Node (PRD 6.1):
    Merges resolved sub-task outputs into a cohesive markdown response.

    F4 Fix: Returns a (response_text, citation_map, evidence_chunks) tuple where
    citation_map maps numeric anchors {1: "citation_string", ...} and evidence_chunks
    contains exact chunk_ids for the 3-chunk evidence drawer (PRD 10.3).
    """
    response_sections: List[str] = []
    citation_map: Dict[int, str] = {}  # {anchor_num: citation_string}
    evidence_chunks: List[Dict[str, Any]] = []
    anchor_counter = 0

    for task in plan.tasks:
        output = task_outputs.get(task.id)
        if not output:
            continue

        if isinstance(output, SearchResult):
            if output.fallback_message:
                response_sections.append(output.fallback_message)
            elif output.chunks:
                # F4 Fix: Number each chunk and build citation map
                # F8 Fix: Retain chunk_id for evidence drawer context
                numbered_chunks = []
                for chunk in output.chunks[:5]:
                    anchor_counter += 1
                    citation_map[anchor_counter] = chunk.citation
                    evidence_chunks.append({
                        "anchor": anchor_counter,
                        "chunk_id": getattr(chunk, "chunk_id", ""),
                        "citation": chunk.citation,
                        "section": getattr(chunk, "section", ""),
                        "department": getattr(chunk, "department", ""),
                        "text": chunk.text,
                    })
                    numbered_chunks.append(
                        f"[{anchor_counter}] [{chunk.citation}]\n{chunk.text}"
                    )
                citation_index = "\n".join(
                    f"[{n}] {c}" for n, c in citation_map.items()
                )
                chunk_block = "\n\n".join(numbered_chunks)
                response_sections.append(
                    f"{chunk_block}\n\nCitation Map:\n{citation_index}"
                )

        elif isinstance(output, list) and output and isinstance(output[0], WebSearchResult):
            # F3 Fix: Use sandboxed_xml (Decision D25 isolation) and give external sources stable anchors.
            xml_blocks = "\n".join(w.sandboxed_xml for w in output)
            external_index = []
            for source in output:
                anchor_counter += 1
                citation_label = f"{source.title} — {source.url}"
                citation_map[anchor_counter] = citation_label
                evidence_chunks.append({
                    "anchor": anchor_counter,
                    "chunk_id": "",  # Opaque web source omitted from Qdrant evidence drawer, verified server-side
                    "citation": citation_label,
                    "section": "External Web Source",
                    "department": "External",
                    "text": source.snippet,
                })
                external_index.append(f"[{anchor_counter}] {citation_label}")
            response_sections.append(
                f"<external_web_sources>\n{xml_blocks}\n</external_web_sources>\n"
                + "External citation map:\n" + "\n".join(external_index)
            )

        elif isinstance(output, str):
            response_sections.append(output)

        elif isinstance(output, dict):
            if output.get("status") == "ACTION_DRAFT_PENDING":
                response_sections.append(output.get("message") or f"**Action Ready for Review:** {output.get('action')}")
            elif output.get("status") == "ACTION_REFUSED":
                response_sections.append(f"**Action Notice:** {output.get('message')}")
            elif output.get("status") == "RATE_LIMITED":
                response_sections.append(f"> {output.get('message')}")
            elif output.get("status") == "SEARCH_UNAVAILABLE":
                # F2 Fix: Search unavailable — do not fabricate sources
                response_sections.append(f"> {output.get('message')}")
            elif output.get("status") == "ADMIN_TOOL_RESULT":
                response_sections.append(output.get("message", "Administrative operation completed."))
            elif output.get("status") == "ACCESS_DENIED":
                response_sections.append(f"**Access Notice:** {output.get('message', 'Access denied.')}")
            elif output.get("items"):  # GitHub code search
                items = [
                    f"- [`{escape_external_untrusted_content(item['name'])}`]({item['html_url']}): {escape_external_untrusted_content(item.get('path') or '')}"
                    for item in output["items"]
                ]
                response_sections.append(f"### GitHub Code Search ({output.get('query')})\n" + "\n".join(items))
            elif "items" in output and output.get("status") == "SUCCESS":
                response_sections.append(f"### GitHub Code Search ({output.get('query')})\nNo matching code files were found in the repository.")
            elif output.get("pull_requests"):  # GitHub PRs
                prs = [
                    f"- [PR #{pr['number']}: {escape_external_untrusted_content(pr['title'])}]({pr['html_url']}) ({pr['state']}, by @{pr['author']})"
                    for pr in output["pull_requests"]
                ]
                response_sections.append("### GitHub Pull Requests\n" + "\n".join(prs))
            elif output.get("issues"):  # GitHub Issues
                issue_lines = []
                for iss in output["issues"]:
                    safe_title = escape_external_untrusted_content(iss.get("title") or "")
                    line = f"- [Issue #{iss['number']}: {safe_title}]({iss['html_url']}) ({iss['state']}, by @{iss['author']})"
                    if iss.get("body"):
                        safe_body = escape_external_untrusted_content(str(iss["body"]))
                        line += f"\n  Description: {safe_body}"
                    issue_lines.append(line)
                section = "### GitHub Issues\n" + "\n".join(issue_lines)
                if output.get("repo_files"):
                    section += "\n\n### Repository Files\n" + "\n".join(f"- `{p}`" for p in output["repo_files"])
                response_sections.append(section)
            elif "issues" in output and output.get("status") == "SUCCESS":
                response_sections.append("### GitHub Issues\nThere are currently no open issues in the connected repository.")
            elif output.get("commits"):
                commits = [
                    f"- [`{c['sha']}`](https://github.com/{output.get('repository')}/commit/{c.get('sha')}) {escape_external_untrusted_content(c.get('message') or '')} (by {c.get('author')}, {c.get('date')})"
                    for c in output["commits"]
                ]
                response_sections.append(f"### GitHub Commit History ({output.get('repository')})\n" + "\n".join(commits))
            elif output.get("comments"):
                cmts = [
                    f"- @{c.get('author')}: {escape_external_untrusted_content(c.get('body') or '')}"
                    for c in output["comments"]
                ]
                response_sections.append(f"### GitHub Issue #{output.get('issue_number')} Comments\n" + "\n".join(cmts))
            elif output.get("diff"):
                safe_diff = escape_external_untrusted_content(str(output["diff"])[:2500])
                response_sections.append(f"### GitHub Pull Request #{output.get('pr_number')} Code Diff\n```diff\n{safe_diff}\n```")
            elif output.get("workflows"):
                wfs = [f"- **{w.get('name')}**: Status `{w.get('status')}`, Conclusion `{w.get('conclusion')}` (Updated: {w.get('updated_at')})" for w in output["workflows"]]
                response_sections.append(f"### GitHub Actions CI/CD Workflows ({output.get('repository')})\n" + "\n".join(wfs))
            elif output.get("files"):  # Google Drive search (with optional opened content)
                files = [
                    f"- [{escape_external_untrusted_content(f['name'])}]({f.get('webViewLink', '#')}) (Type: {f.get('mimeType', 'unknown')})"
                    for f in output["files"]
                ]
                section = f"### Google Drive Search ({output.get('query')})\n" + "\n".join(files)
                opened = output.get("opened_file")
                if isinstance(opened, dict):
                    if opened.get("content"):
                        safe_doc_content = escape_external_untrusted_content(str(opened["content"])[:6000])
                        safe_doc_name = escape_external_untrusted_content(str(opened.get("name") or opened.get("id") or ""))
                        section += f"\n\n### Extracted Document Content: {safe_doc_name}\n{safe_doc_content}"
                    elif opened.get("message"):
                        section += f"\n\n### File Access Notice\n{escape_external_untrusted_content(str(opened['message']))}"
                response_sections.append(section)
            elif "files" in output and output.get("status") == "SUCCESS":  # Google Drive search returned 0 files
                avail = output.get("available_files") or []
                avail_note = ("\nAvailable files in Drive:\n" + "\n".join(f"- {escape_external_untrusted_content(str(n))}" for n in avail)) if avail else ""
                response_sections.append(
                    f"### Google Drive Search ({output.get('query')})\n"
                    f"No file named '{output.get('query')}' was found in the connected Google Drive folder.{avail_note}"
                )
            elif output.get("content"):  # File content read
                file_label = output.get("path") or output.get("name") or output.get("id") or "File"
                safe_content = escape_external_untrusted_content(str(output["content"])[:6000])
                response_sections.append(f"### Document Content: {file_label}\n```\n{safe_content}\n```")
            elif output.get("status") in ("ERROR", "RATE_LIMITED"):
                response_sections.append(f"### Tool Execution Notice\n{output.get('message', 'Service notice occurred.')}")
            else:
                response_sections.append(output.get("message", ""))

    return "\n\n".join(response_sections), citation_map, evidence_chunks


def _topological_layers(tasks: List[PlanTask]) -> List[List[PlanTask]]:
    """Validate task IDs/dependencies and return deterministic topological layers."""
    by_id = {task.id: task for task in tasks}
    if len(by_id) != len(tasks):
        raise ValueError("Execution plan contains duplicate task IDs")
    for task in tasks:
        if task.id in task.depends_on:
            raise ValueError(f"Task {task.id} cannot depend on itself")
        missing = set(task.depends_on) - set(by_id)
        if missing:
            raise ValueError(f"Task {task.id} references missing dependencies: {sorted(missing)}")

    completed: set[int] = set()
    remaining = set(by_id)
    layers: List[List[PlanTask]] = []
    while remaining:
        ready_ids = sorted(
            task_id for task_id in remaining
            if set(by_id[task_id].depends_on).issubset(completed)
        )
        if not ready_ids:
            raise ValueError("Execution plan contains a dependency cycle")
        layers.append([by_id[task_id] for task_id in ready_ids])
        completed.update(ready_ids)
        remaining.difference_update(ready_ids)
    return layers


SYSTEM_DAG_NODES = [
    {"id": "user_query", "label": "User Query Input", "category": "input", "description": "Incoming user prompt and conversational turn"},
    {"id": "memory_context", "label": "User Profile & Memory Context", "category": "context", "description": "Hot profile context and cold archival memory lookup"},
    {"id": "planner", "label": "Query Planning & Decomposition", "category": "orchestration", "description": "Decomposes complex requests into concurrent sub-tasks"},
    {"id": "internal_rag", "label": "Internal Knowledge Retrieval", "category": "retrieval", "description": "Hybrid vector & BM25 retrieval over enterprise document corpus"},
    {"id": "crag_recovery", "label": "Corrective RAG Recovery", "category": "retrieval", "description": "Query reformulation and web/probe recovery on low confidence"},
    {"id": "reranker", "label": "Cross-Encoder Reranking", "category": "retrieval", "description": "Cross-encoder scoring and relevance thresholding"},
    {"id": "github_search", "label": "GitHub Integration", "category": "integration", "description": "Code search, commits, issues, PR diffs, and workflow telemetry"},
    {"id": "drive_search", "label": "Google Drive Integration", "category": "integration", "description": "Document inspection and Google Drive search"},
    {"id": "sql_lookup", "label": "Structured SQL Records", "category": "database", "description": "Secure operational records and database queries"},
    {"id": "web_search", "label": "External Web Search", "category": "web", "description": "Live external web search for public information"},
    {"id": "action_workflow", "label": "Action & Ticket Workflow", "category": "action", "description": "Drafting and executing enterprise Jira tickets/actions"},
    {"id": "admin_ops", "label": "Admin Diagnostics", "category": "admin", "description": "Administrative cluster health and audit inspections"},
    {"id": "direct_chat", "label": "Direct Chat & Disambiguation", "category": "conversational", "description": "General conversational handling and clarification prompts"},
    {"id": "synthesis", "label": "Grounded LLM Synthesis", "category": "synthesis", "description": "Final grounded answer generation with citations and action cards"},
]

SYSTEM_DAG_EDGES = [
    {"source": "user_query", "target": "memory_context"},
    {"source": "memory_context", "target": "planner"},
    {"source": "planner", "target": "internal_rag"},
    {"source": "planner", "target": "github_search"},
    {"source": "planner", "target": "drive_search"},
    {"source": "planner", "target": "sql_lookup"},
    {"source": "planner", "target": "web_search"},
    {"source": "planner", "target": "action_workflow"},
    {"source": "planner", "target": "admin_ops"},
    {"source": "planner", "target": "direct_chat"},
    {"source": "internal_rag", "target": "crag_recovery"},
    {"source": "internal_rag", "target": "reranker"},
    {"source": "crag_recovery", "target": "reranker"},
    {"source": "reranker", "target": "synthesis"},
    {"source": "github_search", "target": "synthesis"},
    {"source": "drive_search", "target": "synthesis"},
    {"source": "sql_lookup", "target": "synthesis"},
    {"source": "web_search", "target": "synthesis"},
    {"source": "action_workflow", "target": "synthesis"},
    {"source": "admin_ops", "target": "synthesis"},
    {"source": "direct_chat", "target": "synthesis"},
]


MAX_DAG_ROUNDS = 3
MAX_TOTAL_TASKS = 8


def _should_reflect_after_round(
    plan: ExecutionPlan,
    task_outputs: Dict[int, Any],
    round_idx: int,
) -> bool:
    """
    Zero-cost short-circuit gate for iterative DAG reflection.
    Skips extra LLM calls when results are already strong or conversational/action-terminal.
    """
    if round_idx >= MAX_DAG_ROUNDS or not plan.tasks or len(plan.tasks) >= MAX_TOTAL_TASKS:
        return False

    for output in task_outputs.values():
        if isinstance(output, dict) and output.get("status") == "ACTION_DRAFT_PENDING":
            return False

    return not all(_task_is_settled(t, task_outputs.get(t.id), single_task=len(plan.tasks) == 1) for t in plan.tasks)


# List-style GitHub/Drive reads that fully answer a request when they are the only task.
_SELF_CONTAINED_LIST_ACTIONS = {
    ToolAction.GITHUB_LIST_ISSUES,
    ToolAction.GITHUB_LIST_PRS,
    ToolAction.GITHUB_COMMIT_HISTORY,
    ToolAction.GITHUB_WORKFLOW_STATUS,
    ToolAction.DRIVE_LIST,
}


def _task_is_settled(task: PlanTask, output: Any, single_task: bool) -> bool:
    """True when another reflection round cannot add anything for this task."""
    if task.type in {PlanTaskType.DIRECT_CHAT, PlanTaskType.ADMIN_OPERATION, PlanTaskType.ACTION_WORKFLOW}:
        return True
    if isinstance(output, dict):
        status = output.get("status")
        if status == "ACCESS_DENIED":
            return True
        if status == "LOOKUP_RESOLVED" and output.get("intent") != "JIRA_ISSUE":
            # SQL records are complete; a Jira ticket may reference a GitHub issue worth fetching
            return True
    if isinstance(output, SearchResult):
        # A search that already had its corrective pass is final: another round would only
        # rephrase the same question and pay for CRAG again.
        if output.crag_attempted:
            return True
        return output.confidence == ConfidenceLevel.HIGH and len(output.chunks) >= 2
    if single_task and task.tool_action in _SELF_CONTAINED_LIST_ACTIONS:
        return isinstance(output, dict) and output.get("status") not in {"ERROR", "INVALID_QUERY"}
    return False


def _format_observations_for_reflection(plan: ExecutionPlan, task_outputs: Dict[int, Any]) -> str:
    """Formats completed task outputs inside untrusted XML observation boundaries for reflection."""
    blocks: List[str] = []
    for task in plan.tasks:
        output = task_outputs.get(task.id)
        summary = "(empty)"
        if isinstance(output, SearchResult):
            if output.chunks:
                top_snippets = "; ".join(f"{c.citation}: {c.text[:160]}" for c in output.chunks[:3])
                summary = f"confidence={output.confidence.value}, chunks={len(output.chunks)}, top=[{top_snippets}]"
            else:
                summary = f"confidence={output.confidence.value}, chunks=0, fallback={output.fallback_message or ''}"
        elif isinstance(output, list):
            summary = f"items={len(output)}, sample={str(output[:2])[:400]}"
        elif isinstance(output, dict):
            ctx = extract_upstream_context({task.id: output})
            meta_parts: List[str] = []
            if ctx.issue_numbers:
                meta_parts.append(f"issues={ctx.issue_numbers[:10]}")
            if ctx.pr_numbers:
                meta_parts.append(f"prs={ctx.pr_numbers[:10]}")
            if ctx.file_paths:
                meta_parts.append(f"paths={ctx.file_paths[:10]}")
            if ctx.drive_file_names:
                meta_parts.append(f"drive_files={ctx.drive_file_names[:10]}")
            if ctx.summaries:
                meta_parts.append("summaries=" + " | ".join(s[:600] for s in ctx.summaries[:3]))
            if not meta_parts:
                meta_parts.append(str(output)[:600])
            summary = "; ".join(meta_parts)
        elif output is not None:
            summary = str(output)[:400]

        blocks.append(
            f'<tool_observation task_id="{task.id}" type="{task.type.value}">\n'
            f"{escape_external_untrusted_content(summary)}\n"
            "</tool_observation>"
        )
    return "\n".join(blocks)


def _record_node_detail(
    node_details: Dict[str, Dict[str, Any]],
    executed_nodes: set[str],
    node_id: str,
    latency: float,
    input_summary: str,
    output_summary: str,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """Records or accumulates execution telemetry for a node across one or more DAG rounds."""
    executed_nodes.add(node_id)
    prev = node_details.get(node_id)
    total_ms = round((float(prev.get("latency_ms", 0.0)) if prev else 0.0) + latency, 2)
    entry: Dict[str, Any] = {
        "status": "completed",
        "latency_ms": total_ms,
        "input_summary": input_summary,
        "output_summary": output_summary,
    }
    if extra:
        entry.update(extra)
    node_details[node_id] = entry


def build_dag_trace(
    query: str,
    plan: ExecutionPlan,
    task_outputs: Dict[int, Any],
    task_latencies: Dict[int, float],
    overall_confidence: ConfidenceLevel,
    stage_latencies: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    spans = stage_latencies or {}
    rounds_executed = getattr(plan, "rounds_executed", 1) or 1
    reflection_notes = list(getattr(plan, "reflection_notes", None) or [])
    executed_nodes: set[str] = {"user_query", "memory_context", "planner", "synthesis"}
    planner_summary = f"Decomposed into {len(plan.tasks)} task(s)"
    if rounds_executed > 1:
        planner_summary += f" across {rounds_executed} round(s)"

    node_details: Dict[str, Dict[str, Any]] = {
        "user_query": {
            "status": "completed",
            "latency_ms": round(float(spans.get("user_query", 0.0)), 2),
            "input_summary": query[:120],
            "output_summary": "Query tokenized and normalized",
        },
        "memory_context": {
            "status": "completed",
            "latency_ms": round(float(spans.get("memory_context", 0.0)), 2),
            "input_summary": "User clearance & active profile preferences",
            "output_summary": "Profile attributes & archival memories evaluated",
        },
        "planner": {
            "status": "completed",
            "latency_ms": round(float(spans.get("planner", 0.0)), 2),
            "input_summary": query[:120],
            "output_summary": planner_summary,
            "rounds_executed": rounds_executed,
            "reflection_notes": reflection_notes,
        },
        "synthesis": {
            "status": "completed",
            "latency_ms": round(float(spans.get("synthesis", 0.0)), 2),
            "input_summary": f"{len(task_outputs)} task output(s)",
            "output_summary": f"Final response synthesized (Confidence: {overall_confidence.value})",
        },
    }

    trace_reranker_model: Optional[str] = None
    for task in plan.tasks:
        latency = round(float(task_latencies.get(task.id, 0.0)), 2)
        output = task_outputs.get(task.id)
        if task.type == PlanTaskType.INTERNAL_RAG:
            chunks_cnt = len(output.chunks) if isinstance(output, SearchResult) else 0
            reranker_model = getattr(output, "reranker_model", None) if isinstance(output, SearchResult) else None
            if reranker_model and not trace_reranker_model:
                trace_reranker_model = reranker_model
            rerank_ms = round(
                float(getattr(output, "rerank_latency_ms", 0.0) if isinstance(output, SearchResult) else spans.get("reranker", 0.0)),
                2,
            )
            crag_ms = round(
                float(getattr(output, "crag_latency_ms", 0.0) if isinstance(output, SearchResult) else spans.get("crag_recovery", 0.0)),
                2,
            )
            has_crag = isinstance(output, SearchResult) and (
                output.confidence in (ConfidenceLevel.FUZZY, ConfidenceLevel.LOW) or crag_ms > 0.0
            )
            retrieval_only_ms = round(max(0.0, latency - rerank_ms - (crag_ms if has_crag else 0.0)), 2)
            _record_node_detail(
                node_details,
                executed_nodes,
                "internal_rag",
                retrieval_only_ms,
                f"Query: {task.query}",
                f"Hybrid retrieved {chunks_cnt} chunk(s) (Confidence: {output.confidence.value if isinstance(output, SearchResult) else 'N/A'})",
            )
            _record_node_detail(
                node_details,
                executed_nodes,
                "reranker",
                rerank_ms,
                f"Reranking candidate chunks for: {task.query[:60]}",
                f"Top score: {output.top_score if isinstance(output, SearchResult) else 'N/A'}",
                extra={"model": reranker_model},
            )
            if has_crag:
                _record_node_detail(
                    node_details,
                    executed_nodes,
                    "crag_recovery",
                    crag_ms,
                    "Confidence low/fuzzy — CRAG single-pass recovery triggered",
                    "Query reformulations and probe executed",
                )
        elif task.type == PlanTaskType.GITHUB_SEARCH:
            action_name = task.tool_action.value if task.tool_action else "search"
            _record_node_detail(
                node_details,
                executed_nodes,
                "github_search",
                latency,
                f"Action: {action_name} | Query: {task.query}",
                f"Status: {output.get('status', 'SUCCESS') if isinstance(output, dict) else 'SUCCESS'}",
            )
        elif task.type == PlanTaskType.DRIVE_SEARCH:
            _record_node_detail(
                node_details,
                executed_nodes,
                "drive_search",
                latency,
                f"Query: {task.query}",
                "Google Drive search and document inspection complete",
            )
        elif task.type == PlanTaskType.STRUCTURED_LOOKUP:
            _record_node_detail(
                node_details,
                executed_nodes,
                "sql_lookup",
                latency,
                f"Query: {task.query}",
                f"Records: {output.get('records_count', 0) if isinstance(output, dict) else 0}",
            )
        elif task.type == PlanTaskType.EXTERNAL_WEB:
            _record_node_detail(
                node_details,
                executed_nodes,
                "web_search",
                latency,
                f"Query: {task.query}",
                f"Retrieved {len(output) if isinstance(output, list) else 0} external result(s)",
            )
        elif task.type == PlanTaskType.ACTION_WORKFLOW:
            _record_node_detail(
                node_details,
                executed_nodes,
                "action_workflow",
                latency,
                f"Action query: {task.query}",
                "Provisioned structured ActionCard draft",
            )
        elif task.type == PlanTaskType.ADMIN_OPERATION:
            _record_node_detail(
                node_details,
                executed_nodes,
                "admin_ops",
                latency,
                f"Diagnostic: {task.tool_action.value if task.tool_action else 'ops'}",
                "Admin telemetry collected",
            )
        elif task.type == PlanTaskType.DIRECT_CHAT:
            _record_node_detail(
                node_details,
                executed_nodes,
                "direct_chat",
                latency,
                f"Conversational query: {task.query[:80]}",
                "Disambiguation or direct response generated",
            )

    for n in SYSTEM_DAG_NODES:
        nid = n["id"]
        if nid not in executed_nodes:
            node_details[nid] = {
                "status": "skipped",
                "latency_ms": 0.0,
                "input_summary": "Branch not scheduled for this execution plan",
                "output_summary": "Skipped",
            }

    edges_with_state = [
        {
            **e,
            "active": (e["source"] in executed_nodes and e["target"] in executed_nodes),
        }
        for e in SYSTEM_DAG_EDGES
    ]

    total_latency = sum(info.get("latency_ms", 0.0) for nid, info in node_details.items() if nid in executed_nodes)

    return {
        "nodes": SYSTEM_DAG_NODES,
        "edges": edges_with_state,
        "executed_node_ids": sorted(list(executed_nodes)),
        "node_details": node_details,
        "total_latency_ms": round(total_latency, 2),
        "confidence": overall_confidence.value,
        "reranker_model": trace_reranker_model,
        "rounds_executed": rounds_executed,
        "reflection_notes": reflection_notes,
    }


def describe_task_step(task: PlanTask) -> Tuple[str, str]:
    """Stage name and user-facing progress message for one planned task."""
    stage, msg = "executing", "Processing task"
    if task.type == PlanTaskType.INTERNAL_RAG:
        stage = "hybrid_search"
        msg = "Searching workspace knowledge base"
    elif task.type == PlanTaskType.GITHUB_SEARCH:
        stage = "github_search"
        if task.tool_action == ToolAction.GITHUB_COMMIT_HISTORY:
            msg = "Fetching repository commit history"
        elif task.tool_action == ToolAction.GITHUB_GET_ISSUE:
            msg = "Fetching GitHub issue details"
        elif task.tool_action == ToolAction.GITHUB_ISSUE_COMMENTS:
            msg = "Reading issue discussion and comments"
        elif task.tool_action == ToolAction.GITHUB_PR_DIFF:
            msg = "Inspecting pull request code diff"
        elif task.tool_action == ToolAction.GITHUB_WORKFLOW_STATUS:
            msg = "Checking CI/CD workflow status"
        elif task.tool_action in (ToolAction.GITHUB_SEARCH_CODE, ToolAction.GITHUB_READ_FILE):
            msg = "Inspecting repository source files"
        else:
            msg = "Querying connected code repository"
    elif task.type == PlanTaskType.DRIVE_SEARCH:
        stage = "drive_search"
        msg = "Searching Google Drive documents"
    elif task.type == PlanTaskType.STRUCTURED_LOOKUP:
        stage = "sql_lookup"
        msg = "Fetching Jira ticket details" if task.tool_action == ToolAction.JIRA_GET_ISSUE else "Fetching operational database records"
    elif task.type == PlanTaskType.EXTERNAL_WEB:
        stage = "web_search"
        msg = "Searching verified external sources"
    elif task.type == PlanTaskType.ACTION_WORKFLOW:
        stage = "action_workflow"
        msg = "Preparing actionable workflow draft"
    elif task.type == PlanTaskType.ADMIN_OPERATION:
        stage = "admin_operation"
        msg = "Running administrative diagnostic"
    elif task.type == PlanTaskType.DIRECT_CHAT:
        stage = "direct_chat"
        msg = "Formulating response"
    return stage, msg


async def orchestrate_dag_execution(
    client: QdrantClient,
    session: AsyncSession,
    user: User,
    query: str,
    history: Optional[List[ChatMessage]] = None,
    retrieval_top_k: int = 5,
    input_latency_ms: float = 0.0,
    memory_latency_ms: float = 0.0,
    on_step: Optional[Callable[[Dict[str, Any]], Awaitable[None]]] = None,
) -> OrchestratorResponse:
    """Plan and execute a bounded iterative Plan-Execute-Reflect DAG in concurrent topological layers.

    Each task in a concurrent layer receives its own AsyncSession because
    SQLAlchemy AsyncSession instances are not safe for concurrent use.
    """
    t_plan0 = time.perf_counter()
    plan = await plan_and_decompose_query(query=query, history=history, user_role=user.role.value)
    planner_ms = (time.perf_counter() - t_plan0) * 1000.0
    plan.rounds_executed = 1
    plan.reflection_notes = []

    task_outputs: Dict[int, Any] = {}
    task_latencies: Dict[int, float] = {}
    all_citations: List[str] = []
    seen_signatures = {task_signature(t) for t in plan.tasks}

    async def run_task(task: PlanTask, layer_size: int) -> tuple[int, Any, List[str], float]:
        t0 = time.perf_counter()
        if on_step is not None:
            position = next((i for i, t in enumerate(plan.tasks, start=2) if t.id == task.id), len(plan.tasks) + 1)
            total = max(3, len(plan.tasks) + 2)
            stage, msg = describe_task_step(task)
            await on_step({
                "step": position,
                "total_steps": total,
                "stage": stage,
                "message": f"[Step {position}/{total}] {msg}",
            })
        upstream = {dep_id: task_outputs[dep_id] for dep_id in task.depends_on if dep_id in task_outputs}
        if layer_size > 1:
            async with async_session() as isolated_session:
                out, cites = await execute_task(task, client, isolated_session, user, upstream, retrieval_top_k=retrieval_top_k, history=history)
        else:
            out, cites = await execute_task(task, client, session, user, upstream, retrieval_top_k=retrieval_top_k, history=history)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return task.id, out, cites, elapsed_ms

    async def _execute_batch(batch_tasks: List[PlanTask]) -> None:
        if not batch_tasks:
            return
        # Run only the new batch's topological layers while allowing dependencies on already-completed tasks
        batch_ids = {t.id for t in batch_tasks}
        scoped = [
            PlanTask(
                id=t.id,
                type=t.type,
                query=t.query,
                tool_action=t.tool_action,
                depends_on=[dep for dep in t.depends_on if dep in batch_ids],
            )
            for t in batch_tasks
        ]
        for layer in _topological_layers(scoped):
            results = await asyncio.gather(*(run_task(next(item for item in batch_tasks if item.id == task.id), len(layer)) for task in layer))
            for task_id, output, citations, elapsed_ms in results:
                task_outputs[task_id] = output
                task_latencies[task_id] = elapsed_ms
                task_obj = next(item for item in plan.tasks if item.id == task_id)
                task_obj.status = "COMPLETED"
                task_obj.output = output
                task_obj.citations = citations
                all_citations.extend(citations)

    # Round 1 execution
    await _execute_batch(list(plan.tasks))

    # Bounded Plan-Execute-Reflect follow-up rounds (up to MAX_DAG_ROUNDS)
    for round_idx in range(1, MAX_DAG_ROUNDS):
        if not _should_reflect_after_round(plan, task_outputs, round_idx):
            break
        if on_step is not None:
            await on_step({
                "step": len(plan.tasks) + 1,
                "total_steps": len(plan.tasks) + 3,
                "stage": "reflecting",
                "message": "Evaluating tool results for follow-up lookups",
            })

        t_ref0 = time.perf_counter()
        observations = _format_observations_for_reflection(plan, task_outputs)
        remaining_budget = min(3, MAX_TOTAL_TASKS - len(plan.tasks))
        next_id = max((t.id for t in plan.tasks), default=0) + 1
        new_tasks, note = await plan_followup_round(
            query=query,
            completed_tasks=list(plan.tasks),
            observations_summary=observations,
            next_task_id=next_id,
            max_new_tasks=remaining_budget,
            user_role=user.role.value,
            seen_signatures=seen_signatures,
        )
        planner_ms += (time.perf_counter() - t_ref0) * 1000.0
        if note:
            plan.reflection_notes.append(f"Round {round_idx + 1}: {note}")
        if not new_tasks:
            break

        for t in new_tasks:
            seen_signatures.add(task_signature(t))
        plan.tasks.extend(new_tasks)
        plan.rounds_executed = round_idx + 1

        if on_step is not None:
            await on_step({
                "step": len(plan.tasks),
                "total_steps": len(plan.tasks) + 2,
                "stage": "executing",
                "message": f"Running follow-up lookup (round {plan.rounds_executed})",
            })
        await _execute_batch(new_tasks)

    t_join0 = time.perf_counter()
    final_text, citation_map, evidence_chunks = synthesis_join_node(plan, task_outputs, all_citations)
    synthesis_join_ms = (time.perf_counter() - t_join0) * 1000.0

    # Overall confidence is the best evidence any document search produced: one weak search
    # in a multi-part question must not throw away the parts that were found.
    search_levels = [o.confidence for o in task_outputs.values() if isinstance(o, SearchResult)]
    if not search_levels or ConfidenceLevel.HIGH in search_levels:
        overall_confidence = ConfidenceLevel.HIGH
    elif ConfidenceLevel.FUZZY in search_levels:
        overall_confidence = ConfidenceLevel.FUZZY
    else:
        overall_confidence = ConfidenceLevel.LOW
    action_draft_payload = None
    for output in task_outputs.values():
        if isinstance(output, dict) and output.get("status") == "ACTION_DRAFT_PENDING" and output.get("draft"):
            action_draft_payload = output["draft"]

    # Citation anchors are assigned in synthesis order; this is the canonical list sent to the UI.
    anchored_citations = list(citation_map.values())
    reranker_scores: List[float] = []
    for output in task_outputs.values():
        if isinstance(output, SearchResult):
            if output.reranker_scores:
                reranker_scores.extend(float(s) for s in output.reranker_scores)
            elif output.chunks:
                reranker_scores.extend(float(chunk.score) for chunk in output.chunks)
            elif output.top_score is not None:
                reranker_scores.append(float(output.top_score))

    rerank_ms = sum(
        float(getattr(out, "rerank_latency_ms", 0.0))
        for out in task_outputs.values()
        if isinstance(out, SearchResult)
    )
    crag_ms = sum(
        float(getattr(out, "crag_latency_ms", 0.0))
        for out in task_outputs.values()
        if isinstance(out, SearchResult)
    )

    stage_latencies: Dict[str, float] = {
        "user_query": input_latency_ms,
        "memory_context": memory_latency_ms,
        "planner": planner_ms,
        "synthesis": synthesis_join_ms,
        "reranker": rerank_ms,
        "crag_recovery": crag_ms,
    }

    dag_trace = build_dag_trace(
        query=query,
        plan=plan,
        task_outputs=task_outputs,
        task_latencies=task_latencies,
        overall_confidence=overall_confidence,
        stage_latencies=stage_latencies,
    )

    return OrchestratorResponse(
        plan=plan,
        final_response=final_text,
        citations=anchored_citations,
        citation_map=citation_map,
        evidence_chunks=evidence_chunks,
        action_draft=action_draft_payload,
        confidence=overall_confidence,
        reranker_scores=reranker_scores,
        top_reranker_score=max(reranker_scores) if reranker_scores else None,
        reranker_model=dag_trace.get("reranker_model"),
        dag_trace=dag_trace,
    )
