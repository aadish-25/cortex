"""EXTERNAL_WEB: live public facts (weather, prices, news, products). The query is de-identified
before it leaves, and results come back wrapped as untrusted, labelled external sources."""
from typing import Any, Dict, List

from backend.models.chat import PlanTask
from backend.services.executors.base import CortexNote, EvidenceBook, ExecutorContext
from backend.services.orchestration.turn_trace import FailureReason
from backend.services.orchestration.web_search_service import (
    WebSearchOutcome,
    WebSearchResult,
    search_web,
)

MAX_WEB_SOURCES = 8


def _dedupe(results: List[WebSearchResult]) -> List[WebSearchResult]:
    seen: set[str] = set()
    out: List[WebSearchResult] = []
    for r in results:
        if r.url not in seen:
            seen.add(r.url)
            out.append(r)
    return out[:MAX_WEB_SOURCES]


async def run(task: PlanTask, ctx: ExecutorContext) -> tuple[Any, List[str]]:
    try:
        outcome = await search_web(task.query)
    except Exception as exc:
        outcome = WebSearchOutcome(status="error")
        ctx.trace.error("web.search", "Web search raised an error", reason=FailureReason.TOOL_ERROR, error=type(exc).__name__)
    attempts = [
        {"provider": a.provider, "status": a.status, "results": a.result_count, "http": a.http_status}
        for a in outcome.attempts
    ]
    results = _dedupe(outcome.results)
    details: Dict[str, Any] = {
        "query": task.query[:120],
        "provider": outcome.provider,
        "search_status": outcome.status,
        "attempts": attempts,
    }
    if not results:
        ctx.trace.warn("web.search", "Web search returned nothing or is unavailable", reason=FailureReason.TOOL_ERROR, **details)
        return {
            "status": "SEARCH_UNAVAILABLE",
            "query": task.query,
            "message": "External search is currently unavailable. No external sources were consulted.",
        }, []
    ctx.trace.ok("web.search", f"{len(results)} web result(s) from {outcome.provider}", urls=[r.url for r in results], **details)
    return results, [r.url for r in results]


def render(output: Any, book: EvidenceBook) -> str:
    if isinstance(output, dict):
        return CortexNote(f"Web Search Notice: {output.get('message', '')}")
    if not isinstance(output, list) or not output:
        return ""
    index: List[str] = []
    for source in output:
        label = f"{source.title} — {source.url}"
        anchor = book.add(
            citation=label, text=source.snippet, section="External Web Source", department="External",
            web={"title": source.title, "url": source.url, "snippet": source.snippet},
        )
        index.append(f"[{anchor}] {label}")
    xml_blocks = "\n".join(w.sandboxed_xml for w in output)
    return (
        f"<external_web_sources>\n{xml_blocks}\n</external_web_sources>\n"
        "External citation map:\n" + "\n".join(index)
    )
