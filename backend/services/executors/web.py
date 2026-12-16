"""EXTERNAL_WEB: live public facts (weather, prices, news). The query is de-identified before it
leaves, and results come back wrapped as untrusted, labelled external sources."""
from typing import Any, List

from backend.models.chat import PlanTask
from backend.services.executors.base import EvidenceBook, ExecutorContext
from backend.services.orchestration.turn_trace import FailureReason
from backend.services.orchestration.web_search_service import WebSearchResult, execute_web_search


async def run(task: PlanTask, ctx: ExecutorContext) -> tuple[Any, List[str]]:
    try:
        results: List[WebSearchResult] = await execute_web_search(
            query=task.query, max_results=3, user_id=ctx.user.id, session=ctx.session
        )
    except Exception as exc:
        results = []
        ctx.trace.error("web.search", "Web search raised an error", reason=FailureReason.TOOL_ERROR, error=str(exc))
    if not results:
        ctx.trace.warn("web.search", "Web search returned nothing or is unavailable", reason=FailureReason.TOOL_ERROR)
        return {
            "status": "SEARCH_UNAVAILABLE",
            "query": task.query,
            "message": "External search is currently unavailable. No external sources were consulted.",
        }, []
    ctx.trace.ok("web.search", f"{len(results)} web result(s)", urls=[r.url for r in results])
    return results, [r.url for r in results]


def render(output: Any, book: EvidenceBook) -> str:
    if isinstance(output, dict):
        return f"> {output.get('message', '')}"
    if not isinstance(output, list) or not output:
        return ""
    index: List[str] = []
    for source in output:
        label = f"{source.title} — {source.url}"
        anchor = book.add(citation=label, text=source.snippet, section="External Web Source", department="External")
        index.append(f"[{anchor}] {label}")
    xml_blocks = "\n".join(w.sandboxed_xml for w in output)
    return (
        f"<external_web_sources>\n{xml_blocks}\n</external_web_sources>\n"
        "External citation map:\n" + "\n".join(index)
    )
