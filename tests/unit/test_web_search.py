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


def _ctx(seed_web=None):
    return ExecutorContext(client=MagicMock(), session=MagicMock(), user=MagicMock(), trace=TurnTrace(),
                           seed_web=seed_web or [])


async def test_empty_search_still_uses_the_earlier_answers_sources():
    seeds = [{"title": "Mouse list", "url": "https://example.com/mice", "snippet": "Logitech G203 Rs 1,495"}]
    empty = wss.WebSearchOutcome(status=wss.STATUS_BLOCKED,
                                 attempts=[wss.SearchAttempt("duckduckgo", wss.STATUS_BLOCKED, 0, 202)])
    with patch.object(web_executor, "search_web", new=AsyncMock(return_value=empty)):
        output, cites = await web_executor.run(PlanTask(id=1, type=PlanTaskType.EXTERNAL_WEB, query="mouse details"), _ctx(seeds))
    assert [r.url for r in output] == ["https://example.com/mice"] and cites == ["https://example.com/mice"]


async def test_fresh_and_seed_results_merge_by_url():
    seeds = [{"title": "Old", "url": "https://example.com/a", "snippet": "old"},
             {"title": "Old B", "url": "https://example.com/b", "snippet": "b"}]
    fresh = wss.WebSearchOutcome(results=[wss._to_result(("New A", "https://example.com/a", "new"))],
                                 provider="serpapi", status=wss.STATUS_OK)
    with patch.object(web_executor, "search_web", new=AsyncMock(return_value=fresh)):
        output, _ = await web_executor.run(PlanTask(id=1, type=PlanTaskType.EXTERNAL_WEB, query="q"), _ctx(seeds))
    assert [(r.title, r.url) for r in output] == [("New A", "https://example.com/a"), ("Old B", "https://example.com/b")]


async def test_nothing_anywhere_returns_search_unavailable():
    with patch.object(web_executor, "search_web", new=AsyncMock(return_value=wss.WebSearchOutcome())):
        output, cites = await web_executor.run(PlanTask(id=1, type=PlanTaskType.EXTERNAL_WEB, query="q"), _ctx())
    assert output["status"] == "SEARCH_UNAVAILABLE" and cites == []


def test_render_saves_web_sources_for_follow_ups():
    book = EvidenceBook()
    web_executor.render([wss._to_result(("T", "https://example.com/x", "s"))], book)
    assert book.evidence_chunks[0]["web"] == {"title": "T", "url": "https://example.com/x", "snippet": "s"}


def _user():
    user = MagicMock()
    user.role.value = "Employee"
    return user


async def test_web_follow_up_gets_seeds_web_replan_and_saves_sources():
    history = [
        ChatMessage(role=ChatRole.USER, content="best mouse under 2000"),
        ChatMessage(role=ChatRole.ASSISTANT, content="G203 [1]", route="EXTERNAL_WEB",
                    evidence={"web": [{"title": "Mouse list", "url": "https://example.com/mice", "snippet": "G203"}]}),
    ]
    plan = ExecutionPlan(original_query="gimme details",
                         tasks=[PlanTask(id=1, type=PlanTaskType.GENERAL_KNOWLEDGE, query="mouse details")])
    seen = {}

    async def fake_run(task, ctx):
        seen["type"], seen["seeds"] = task.type, ctx.seed_web
        return [wss._to_result(("Mouse list", "https://example.com/mice", "G203 Rs 1,495"))], ["https://example.com/mice"]

    replan = AsyncMock(return_value=([], "enough"))
    routed = RouteResult(plan=plan, refers_to_turn=1, elaborate=True)
    with patch.object(orch, "route_message", new=AsyncMock(return_value=routed)), \
         patch.object(orch, "run_part", new=fake_run), patch.object(orch, "replan", new=replan):
        res = await orch.orchestrate_turn(MagicMock(), MagicMock(), _user(), "gimme details", history=history)
    assert seen["type"] == PlanTaskType.EXTERNAL_WEB and seen["seeds"][0]["url"] == "https://example.com/mice"
    assert replan.await_args.kwargs["allow_web"] is True
    assert res.evidence_record["web"][0]["url"] == "https://example.com/mice"
    assert res.sources_unavailable is False


async def test_every_tool_failing_is_flagged_and_named():
    plan = ExecutionPlan(original_query="q", tasks=[PlanTask(id=1, type=PlanTaskType.EXTERNAL_WEB, query="q")])

    async def fake_run(task, ctx):
        return {"status": "SEARCH_UNAVAILABLE", "message": "down"}, []

    with patch.object(orch, "route_message", new=AsyncMock(return_value=RouteResult(plan=plan))), \
         patch.object(orch, "run_part", new=fake_run), patch.object(orch, "replan", new=AsyncMock(return_value=([], None))):
        res = await orch.orchestrate_turn(MagicMock(), MagicMock(), _user(), "q")
    assert res.sources_unavailable is True and res.unavailable_routes == ["EXTERNAL_WEB"]
    assert "live web search" in sources_unavailable_notice(res.unavailable_routes)


async def test_mixed_turn_does_not_allow_web_in_replan():
    plan = ExecutionPlan(original_query="q", tasks=[
        PlanTask(id=1, type=PlanTaskType.EXTERNAL_WEB, query="q"),
        PlanTask(id=2, type=PlanTaskType.GITHUB_SEARCH, query="q"),
    ])

    async def fake_run(task, ctx):
        return {"status": "OK", "message": "x"}, []

    replan = AsyncMock(return_value=([], None))
    with patch.object(orch, "route_message", new=AsyncMock(return_value=RouteResult(plan=plan))), \
         patch.object(orch, "run_part", new=fake_run), patch.object(orch, "replan", new=replan), \
         patch.object(orch, "async_session", MagicMock()):
        await orch.orchestrate_turn(MagicMock(), MagicMock(), _user(), "q")
    assert replan.await_args.kwargs["allow_web"] is False
