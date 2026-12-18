"""Web search: provider fallback with recorded attempts, SerpApi parsing, the web executor with
earlier-answer seeds, and the orchestrator's web follow-ups and all-tools-failed flag."""
from unittest.mock import AsyncMock, MagicMock, patch

from backend.models.chat import ChatMessage, ChatRole, ExecutionPlan, PlanTask, PlanTaskType
from backend.services.executors import web as web_executor
from backend.services.executors.base import EvidenceBook, ExecutorContext
from backend.services.orchestration import orchestrator as orch
from backend.services.orchestration import web_search_service as wss
from backend.services.orchestration.chat_service import sources_unavailable_notice
from backend.services.orchestration.router import RouteResult
from backend.services.orchestration.turn_trace import TurnTrace


def _providers(*fns):
    return patch.object(wss, "_providers", return_value=list(fns))


async def test_falls_back_to_the_next_provider_and_records_every_attempt():
    async def serp(client, q, n):
        raise wss.ProviderBlocked(429)

    async def tavily(client, q, n):
        return [], 200

    async def ddg(client, q, n):
        return [("Mouse list", "https://example.com/mice", "Logitech G203 Rs 1,495")], 200

    with _providers(("serpapi", serp), ("tavily", tavily), ("duckduckgo", ddg)):
        out = await wss.search_web("best mouse under 2000")
    assert out.provider == "duckduckgo" and out.status == wss.STATUS_OK
    assert [(a.provider, a.status, a.result_count, a.http_status) for a in out.attempts] == [
        ("serpapi", "blocked", 0, 429), ("tavily", "empty", 0, 200), ("duckduckgo", "ok", 1, 200),
    ]
    assert "<untrusted_web_source" in out.results[0].sandboxed_xml


async def test_all_providers_blocked_or_failing_reports_blocked():
    async def serp(client, q, n):
        raise wss.ProviderBlocked(403)

    async def ddg(client, q, n):
        raise RuntimeError("network down")

    with _providers(("serpapi", serp), ("duckduckgo", ddg)):
        out = await wss.search_web("anything")
    assert out.results == [] and out.status == wss.STATUS_BLOCKED
    assert [a.status for a in out.attempts] == ["blocked", "error"]


async def test_query_is_deidentified_before_it_leaves():
    sent = {}

    async def ddg(client, q, n):
        sent["q"] = q
        return [], 200

    with _providers(("duckduckgo", ddg)):
        await wss.search_web("mail me at someone@example.com about Project Cortex")
    assert "someone@example.com" not in sent["q"] and "Cortex" not in sent["q"]


def test_serpapi_payload_keeps_answer_box_prices_and_snippets():
    data = {
        "answer_box": {"title": "Top pick", "link": "https://a.example/top", "answer": "Logitech G304"},
        "shopping_results": [{"title": "Logitech G304", "link": "https://shop.example/g304",
                              "price": "Rs 1,795", "rating": 4.5, "reviews": 120, "source": "Amazon.in"}],
        "organic_results": [{"title": "Best mice", "link": "https://blog.example/mice", "snippet": "Our picks",
                             "rich_snippet": {"top": {"extensions": ["Updated Dec 2026"]}}},
                            {"title": "No link"}],
    }
    raw = wss.parse_serpapi_payload(data, 6)
    assert [r[1] for r in raw] == ["https://a.example/top", "https://shop.example/g304", "https://blog.example/mice"]
    assert "Rs 1,795" in raw[1][2] and "rating 4.5 (120 reviews)" in raw[1][2]
    assert "Updated Dec 2026" in raw[2][2]


def _ctx():
    return ExecutorContext(client=MagicMock(), session=MagicMock(), user=MagicMock(), trace=TurnTrace())


async def test_nothing_anywhere_returns_search_unavailable():
    with patch.object(web_executor, "search_web", new=AsyncMock(return_value=wss.WebSearchOutcome())):
        output, cites = await web_executor.run(PlanTask(id=1, type=PlanTaskType.EXTERNAL_WEB, query="q"), _ctx())
    assert output["status"] == "SEARCH_UNAVAILABLE" and cites == []


def test_render_saves_web_sources_on_the_message():
    book = EvidenceBook()
    web_executor.render([wss._to_result(("T", "https://example.com/x", "s"))], book)
    assert book.evidence_chunks[0]["web"] == {"title": "T", "url": "https://example.com/x", "snippet": "s"}


def _user():
    user = MagicMock()
    user.role.value = "Employee"
    return user


async def test_every_tool_failing_is_flagged_and_named():
    plan = ExecutionPlan(original_query="q", tasks=[PlanTask(id=1, type=PlanTaskType.EXTERNAL_WEB, query="q")])

    async def fake_run(task, ctx):
        return {"status": "SEARCH_UNAVAILABLE", "message": "down"}, []

    with patch.object(orch, "route_message", new=AsyncMock(return_value=RouteResult(plan=plan))), \
         patch.object(orch, "run_part", new=fake_run):
        res = await orch.orchestrate_turn(MagicMock(), MagicMock(), _user(), "q")
    assert res.sources_unavailable is True and res.unavailable_routes == ["EXTERNAL_WEB"]
    assert "live web search" in sources_unavailable_notice(res.unavailable_routes)


