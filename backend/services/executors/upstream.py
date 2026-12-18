"""What a later part (or the replan step) gets to see of earlier parts' results.

`extract_upstream_context` gives a dependent part typed entities (issue numbers, file names,
Drive ids) and short summaries of only the parts it depends on. `format_observations` gives the
replan step a short, escaped summary of everything that ran.
"""
import re
from typing import Any, Dict, List

from backend.models.chat import PlanTask, UpstreamContext
from backend.services.executors.base import relevant_excerpt
from backend.services.orchestration.web_search_service import WebSearchResult, escape_external_untrusted_content
from backend.services.retrieval.retrieval_service import SearchResult

_ISSUE_REF_RE = re.compile(r"(?:issues|pull)/(\d+)\b")


def extract_upstream_context(scoped: Dict[int, Any]) -> UpstreamContext:
    ctx = UpstreamContext(raw_tasks=dict(scoped or {}))
    for dep_id in sorted((scoped or {}).keys()):
        output = scoped[dep_id]
        if not output:
            continue
        if isinstance(output, SearchResult):
            if output.chunks:
                ctx.summaries.extend(f"{c.citation}: {c.text}" for c in output.chunks[:5])
            elif output.fallback_message:
                ctx.summaries.append(output.fallback_message)
        elif isinstance(output, list):
            for item in output:
                if isinstance(item, WebSearchResult):
                    ctx.summaries.append(f"{item.title} ({item.url}): {item.snippet}")
                else:
                    ctx.summaries.append(str(item))
        elif isinstance(output, str):
            if output.strip():
                ctx.summaries.append(output.strip())
        elif isinstance(output, dict):
            _from_dict(output, ctx)
    return ctx


def _from_dict(output: Dict[str, Any], ctx: UpstreamContext) -> None:
    # GitHub through MCP: tool results as text; issue/PR numbers come from their URLs.
    for step in output.get("steps") or []:
        result = str(step.get("result") or "")
        for num in _ISSUE_REF_RE.findall(result):
            n = int(num)
            if n not in ctx.issue_numbers:
                ctx.issue_numbers.append(n)
        path = (step.get("arguments") or {}).get("path")
        if path and str(path) not in ctx.file_paths:
            ctx.file_paths.append(str(path))
        ctx.summaries.append(f"GitHub {step.get('tool')}: {result[:1200]}")

    # Google Drive files and an opened file.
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
            excerpt = relevant_excerpt(str(opened["content"]), str(output.get("query") or ""), 1500)
            ctx.summaries.append(f"Drive Document `{opened.get('name') or opened.get('id')}`:\n{excerpt}")

    # SQL / Jira lookups and other messages.
    if output.get("message") and not (output.get("files") or output.get("steps")):
        ctx.summaries.append(str(output["message"]))
    if output.get("data") is not None:
        ctx.summaries.append(f"Lookup Data: {output['data']}")


def format_observations(tasks: List[PlanTask], outputs: Dict[int, Any]) -> str:
    """Escaped, untrusted-tagged summaries of every part that ran, for the replan step."""
    blocks: List[str] = []
    for task in tasks:
        output = outputs.get(task.id)
        if isinstance(output, SearchResult):
            if output.chunks:
                top = "; ".join(f"{c.citation}: {c.text[:800]}" for c in output.chunks[:3])
                summary = f"confidence={output.confidence.value}, chunks={len(output.chunks)}, top=[{top}]"
            else:
                summary = f"confidence={output.confidence.value}, chunks=0 (nothing usable found)"
        elif output is None:
            summary = "(no result)"
        else:
            ctx = extract_upstream_context({task.id: output})
            meta: List[str] = []
            if isinstance(output, dict) and output.get("status") in ("ACCESS_DENIED", "TOOL_ERROR", "ERROR", "SEARCH_UNAVAILABLE"):
                meta.append(f"status={output['status']}")
            if isinstance(output, list) and output and all(isinstance(i, WebSearchResult) for i in output):
                meta.append(f"web_results={len(output)}")
            if ctx.issue_numbers:
                meta.append(f"issues={ctx.issue_numbers[:10]}")
            if ctx.file_paths:
                meta.append(f"paths={ctx.file_paths[:10]}")
            if ctx.drive_file_names:
                meta.append(f"drive_files={ctx.drive_file_names[:10]}")
            if ctx.summaries:
                meta.append("summaries=" + " | ".join(s[:600] for s in ctx.summaries[:3]))
            summary = "; ".join(meta) or str(output)[:600]
        blocks.append(
            f'<observation part="{task.id}" route="{task.type.value}">\n'
            f"{escape_external_untrusted_content(summary)}\n"
            "</observation>"
        )
    return "\n".join(blocks)
