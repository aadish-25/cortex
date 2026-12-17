"""EXTERNAL_WEB: live public facts (weather, prices, news, products). The query is de-identified
before it leaves, and results come back wrapped as untrusted, labelled external sources.

A follow-up on an earlier web answer gets that answer's sources as seeds: they are sanitised again
and merged with the fresh results, so an empty or thin new search still has what the user saw."""
from typing import Any, Dict, List

from backend.models.chat import PlanTask
from backend.services.executors.base import CortexNote, EvidenceBook, ExecutorContext
from backend.services.orchestration.turn_trace import FailureReason
from backend.services.orchestration.web_search_service import (
    WebSearchOutcome,
    WebSearchResult,
    rebuild_web_result,
    search_web,
)

MAX_WEB_SOURCES = 8


def _seed_results(seeds: List[Dict[str, str]]) -> List[WebSearchResult]:
    out: List[WebSearchResult] = []
    for s in seeds:
        r = rebuild_web_result(s.get("title", ""), s.get("url", ""), s.get("snippet", ""))
        if r is not None:
            out.append(r)
    return out


def _merge(fresh: List[WebSearchResult], seeds: List[WebSearchResult]) -> List[WebSearchResult]:
    seen: set[str] = set()
    merged: List[WebSearchResult] = []
    for r in fresh + seeds:
        if r.url in seen:
            continue
        seen.add(r.url)
        merged.append(r)
    return merged[:MAX_WEB_SOURCES]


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
    seeds = _seed_results(ctx.seed_web)
    results = _merge(outcome.results, seeds)
    details: Dict[str, Any] = {
        "query": task.query[:120],
        "provider": outcome.provider,
        "search_status": outcome.status,
        "attempts": attempts,
        "reused_from_earlier_answer": len(seeds) or None,
    }
    if not results:
        ctx.trace.warn("web.search", "Web search returned nothing or is unavailable", reason=FailureReason.TOOL_ERROR, **details)
        return {
            "status": "SEARCH_UNAVAILABLE",
            "query": task.query,
            "message": "External search is currently unavailable. No external sources were consulted.",
        }, []
    if outcome.results:
        ctx.trace.ok("web.search", f"{len(outcome.results)} web result(s) from {outcome.provider}", urls=[r.url for r in results], **details)
    else:
        ctx.trace.warn("web.search", f"New search found nothing; reusing {len(seeds)} source(s) from the earlier answer",
                       reason=FailureReason.TOOL_ERROR, **details)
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
