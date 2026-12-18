"""Connectors (Drive, GitHub, Jira) run only when the current message names them; the router's
generic-RAG defaults, Drive file reading and the answer prompt."""
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.models.chat import ChatMessage, ChatRole, ExecutionPlan, PlanTask, PlanTaskType, ToolAction
from backend.services import executors
from backend.services.executors import CONNECTORS, mentioned_connectors, named_in_message
from backend.services.executors.base import relevant_excerpt
from backend.services.orchestration import orchestrator as orch
from backend.services.orchestration import router
from backend.services.orchestration.router import RouteResult, RouterDecision, RouterPart, route_message

LLM = "backend.services.orchestration.router.llm_service"


async def _route(message, *decisions, history=None):
    gen = AsyncMock(side_effect=list(decisions))
    with patch(f"{LLM}.is_configured", return_value=True), patch(f"{LLM}.generate_structured", new=gen):
        result = await route_message(message, history=history, user_role="Employee")
    return result, gen


def _drive_part(**kw):
    return RouterPart(id=1, route=PlanTaskType.DRIVE_SEARCH, query="SRS answer engine",
                      tool_action=ToolAction.DRIVE_SEARCH, **kw)


# ---------- registry and mention check ----------

def test_registry_is_built_from_executors():
    assert {"drive", "github", "jira"} <= set(CONNECTORS)
    block = router._named_connectors_block(set(CONNECTORS))
    for c in CONNECTORS.values():
        assert f"@{c.name}" in block


def test_named_in_message_needs_the_word_or_mention():
    assert named_in_message("find the SRS in @drive") == {"drive"}
    assert named_in_message("check my Drive and GitHub") == {"drive", "github"}
    assert named_in_message("@cat hello") == set()
    assert named_in_message("I took a test-drive") == set()


def test_only_the_current_message_counts():
    assert mentioned_connectors("@drive find the SRS") == {"drive"}
    assert mentioned_connectors("which jira spaces do you have") == {"jira"}
    assert mentioned_connectors("what is the answer engine") == set()


@pytest.mark.asyncio
async def test_router_is_told_which_connectors_the_message_names():
    result, gen = await _route("which jira spaces u have", RouterDecision(parts=[
        RouterPart(id=1, route=PlanTaskType.STRUCTURED_LOOKUP, query="list Jira spaces", tool_action=ToolAction.JIRA_LIST_PROJECTS)]))
    prompt = gen.await_args.kwargs["prompt"]
    assert "<named_connectors>\n- @jira" in prompt and "@drive" not in prompt
    assert result.plan.tasks[0].tool_action == ToolAction.JIRA_LIST_PROJECTS
    _, gen = await _route("what is the answer engine", RouterDecision(parts=[
        RouterPart(id=1, route=PlanTaskType.INTERNAL_RAG, query="answer engine")]))
    assert "<named_connectors>\nnone\n</named_connectors>" in gen.await_args.kwargs["prompt"]


# ---------- routing ----------

@pytest.mark.asyncio
async def test_connector_part_kept_when_message_names_it():
    result, _ = await _route("@drive find the SRS", RouterDecision(parts=[_drive_part()]))
    assert result.plan.tasks[0].type == PlanTaskType.DRIVE_SEARCH
    assert result.tools_mentioned == ["drive"]
    assert result.connector_downgrades == []


@pytest.mark.asyncio
async def test_drive_from_an_earlier_turn_does_not_stick():
    history = [
        ChatMessage(role=ChatRole.USER, content="@drive find the SRS"),
        ChatMessage(role=ChatRole.ASSISTANT, content="Found SRS.pdf", route="DRIVE_SEARCH"),
    ]
    decision = RouterDecision(parts=[_drive_part()])
    result, _ = await _route("what is the answer engine", decision, history=history)
    task = result.plan.tasks[0]
    assert task.type == PlanTaskType.INTERNAL_RAG
    assert task.tool_action is None
    assert task.query == "SRS answer engine"
    assert result.connector_downgrades == ["drive"]


@pytest.mark.asyncio
async def test_unknown_mention_never_reaches_a_connector():
    decision = RouterDecision(parts=[RouterPart(id=1, route=PlanTaskType.GITHUB_SEARCH, query="hello")])
    result, _ = await _route("@cat hello", decision)
    assert result.plan.tasks[0].type == PlanTaskType.INTERNAL_RAG
    assert result.tools_mentioned == []


@pytest.mark.asyncio
async def test_jira_read_needs_a_jira_mention_but_ticket_drafts_do_not():
    decision = RouterDecision(parts=[
        RouterPart(id=1, route=PlanTaskType.STRUCTURED_LOOKUP, query="ENG-12", tool_action=ToolAction.JIRA_GET_ISSUE, jira_key="ENG-12"),
        RouterPart(id=2, route=PlanTaskType.ACTION_WORKFLOW, query="raise a ticket"),
        RouterPart(id=3, route=PlanTaskType.STRUCTURED_LOOKUP, query="leave", tool_action=ToolAction.SQL_LEAVE_BALANCE),
    ])
    result, _ = await _route("status of ENG-12, raise a ticket, and my leave balance", decision)
    types = [t.type for t in result.plan.tasks]
    assert types == [PlanTaskType.INTERNAL_RAG, PlanTaskType.ACTION_WORKFLOW, PlanTaskType.STRUCTURED_LOOKUP]
    assert result.plan.tasks[0].jira_key is None


def _user():
    user = MagicMock()
    user.role.value = "Employee"
    return user


@pytest.mark.asyncio
async def test_file_links_alone_are_not_sufficient():
    plan = ExecutionPlan(original_query="q", tasks=[
        PlanTask(id=1, type=PlanTaskType.DRIVE_SEARCH, query="answer engine in the SRS", tool_action=ToolAction.DRIVE_SEARCH),
    ])
    ran = []

    async def fake_run(task, ctx):
        ran.append(task)
        if task.tool_action == ToolAction.DRIVE_READ_FILE:
            assert ctx.upstream.drive_file_ids == ["f1"]
            return {"status": "SUCCESS", "query": task.query, "files": [{"id": "f1", "name": "SRS.pdf"}],
                    "opened_file": {"id": "f1", "name": "SRS.pdf", "content": "Answer engine ..."}}, []
        return {"status": "SUCCESS", "query": task.query, "files": [{"id": "f1", "name": "SRS.pdf", "webViewLink": "x"}]}, ["x"]

    routed = RouteResult(plan=plan)
    with patch.object(orch, "route_message", new=AsyncMock(return_value=routed)), \
         patch.object(orch, "run_part", new=fake_run):
        res = await orch.orchestrate_turn(MagicMock(), MagicMock(), _user(), "@drive what does the SRS say")
    assert [t.tool_action for t in ran] == [ToolAction.DRIVE_SEARCH, ToolAction.DRIVE_READ_FILE]
    assert ran[1].depends_on == [1]
    assert "Answer engine" in res.final_response


@pytest.mark.asyncio
async def test_confidence_not_recorded_when_no_retrieval_ran():
    plan = ExecutionPlan(original_query="q", tasks=[PlanTask(id=1, type=PlanTaskType.GENERAL_KNOWLEDGE, query="what is idempotent")])
    with patch.object(orch, "route_message", new=AsyncMock(return_value=RouteResult(plan=plan))), \
         patch.object(orch, "run_part", new=AsyncMock(return_value=("GENERAL_KNOWLEDGE_CONTEXT:\nok", []))):
        res = await orch.orchestrate_turn(MagicMock(), MagicMock(), _user(), "what is idempotent")
    assert res.evidence_record["confidence"] is None


# ---------- Drive reads the whole file ----------

def test_relevant_excerpt_finds_text_past_the_first_pages():
    filler = "Introduction and scope of the project. " * 400  # ~15k chars before the answer
    text = filler + "Module 6: the AI answer engine ranks recommendations. " + filler
    out = relevant_excerpt(text, "answer engine", budget=2000)
    assert "AI answer engine" in out
    assert len(out) <= 2000 + 20
    assert relevant_excerpt("short text", "anything") == "short text"


def test_drive_render_shows_the_relevant_part_of_a_long_file():
    from backend.services.executors import drive
    from backend.services.executors.base import EvidenceBook

    content = ("x" * 9000) + " pricing tiers are Basic and Pro " + ("y" * 9000)
    out = {"status": "SUCCESS", "query": "pricing tiers", "files": [{"id": "1", "name": "Spec.pdf"}],
           "opened_file": {"id": "1", "name": "Spec.pdf", "content": content}}
    assert "pricing tiers are Basic and Pro" in drive.render(out, EvidenceBook())


# ---------- availability for the @ menu ----------

def test_available_connectors_flags(monkeypatch):
    fake = {
        "on": executors.Connector("on", "On", PlanTaskType.DRIVE_SEARCH, "", lambda t: False, lambda: True, lambda u: (True, "")),
        "denied": executors.Connector("denied", "Denied", PlanTaskType.DRIVE_SEARCH, "", lambda t: False, lambda: True, lambda u: (False, "no")),
        "off": executors.Connector("off", "Off", PlanTaskType.DRIVE_SEARCH, "", lambda t: False, lambda: False, lambda u: (True, "")),
    }
    monkeypatch.setattr(executors, "CONNECTORS", fake)
    flags = {c["name"]: (c["configured"], c["available"]) for c in executors.available_connectors(MagicMock())}
    assert flags == {"on": (True, True), "denied": (True, False), "off": (False, False)}


# ---------- answer prompt ----------

def test_answer_prompt_is_generic_rag_and_knows_web_search():
    from backend.services.orchestration.chat_service import build_sandboxed_prompt

    system, _ = build_sandboxed_prompt("hi", "", [])
    assert "Cortex can search the web" in system
    assert "Clarification Request" not in system
    assert "Do not fill gaps from general knowledge" not in system
    assert "enterprise AI assistant for internal corporate operations" not in system


@pytest.mark.asyncio
async def test_action_from_another_route_is_dropped():
    # Seen with the real model: "check the ingested docs not drive" came back as INTERNAL_RAG/drive_read_file.
    decision = RouterDecision(parts=[
        RouterPart(id=1, route=PlanTaskType.INTERNAL_RAG, query="answer engine", tool_action=ToolAction.DRIVE_READ_FILE),
    ])
    result, _ = await _route("check the ingested docs not drive", decision)
    assert result.plan.tasks[0].type == PlanTaskType.INTERNAL_RAG
    assert result.plan.tasks[0].tool_action is None
