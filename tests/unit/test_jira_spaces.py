"""Ticket department and Jira space choice, the Jira space list, connector facts in chat context,
and the router having no way to write answer text itself. No real Jira call is made."""
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.models.action_draft import ActionDraftCreateRequest
from backend.models.chat import PlanTask, PlanTaskType, ToolAction
from backend.models.enums import Role
from backend.services.executors import base as executor_base
from backend.services.integrations.jira_service import jira_service
from backend.services.orchestration import action_engine as engine_mod
from backend.services.orchestration.action_guard import ActionFeasibilityResult
from backend.services.orchestration.router import RouterDecision, RouterPart, route_message

LLM = "backend.services.orchestration.router.llm_service"


def _user(dept="Enterprise", role=Role.ADMIN):
    user = MagicMock()
    user.id = __import__("uuid").uuid4()
    user.department = dept
    user.role = role
    user.is_active = True
    user.email = "someone@example.test"
    return user


def _session():
    session = MagicMock()
    session.commit = AsyncMock()
    session.refresh = AsyncMock()
    return session


# ---------- department -> space ----------

def test_project_for_department_never_falls_back():
    assert jira_service.project_for_department("Finance") == "FNA"
    assert jira_service.project_for_department("finance department") == "FNA"
    assert jira_service.project_for_department("Enterprise") is None
    assert jira_service.project_for_department("") is None


@pytest.mark.asyncio
async def test_without_jira_an_unknown_department_goes_to_default_with_a_note():
    # Jira can't be asked (tests never call it): the seed map answers, else the default space.
    key, note, choices = await engine_mod._space_for("Enterprise")
    assert key == jira_service.default_project_key and choices == []
    assert note and "Enterprise" in note
    assert await engine_mod._space_for("Finance") == ("FNA", None, [])


async def _draft(request, user, guard_dept):
    guard = AsyncMock(return_value=ActionFeasibilityResult(is_feasible=True, department=guard_dept, title="Audit FY 2026-27"))
    with patch.object(engine_mod.action_guard, "evaluate", new=guard):
        resp = await engine_mod.action_engine.create_draft(_session(), user, request)
    return resp, guard


@pytest.mark.asyncio
async def test_finance_request_from_another_department_lands_in_finance():
    # The reported bug: an "Enterprise" user asked for a finance ticket and got the default space.
    resp, guard = await _draft(ActionDraftCreateRequest(query="raise a ticket for finance: start the audit"), _user(), "Finance")
    assert guard.await_args.kwargs["department_hint"] is None  # the user's own department is no hint
    assert (resp.department, resp.project_key, resp.routing_note) == ("Finance", "FNA", None)


@pytest.mark.asyncio
async def test_typed_department_wins_over_guard_and_user():
    resp, guard = await _draft(ActionDraftCreateRequest(query="audit", department="Finance"), _user("Engineering"), "Engineering")
    assert guard.await_args.kwargs["department_hint"] == "Finance"
    assert resp.project_key == "FNA"


@pytest.mark.asyncio
async def test_action_executor_passes_the_router_department():
    from backend.services.executors import action

    seen = {}

    async def fake_create(session, user, request):
        seen["dept"] = request.department
        raise RuntimeError("stop here")

    ctx = MagicMock()
    ctx.upstream = executor_base.UpstreamContext()
    with patch.object(engine_mod.action_engine, "create_draft", new=fake_create):
        await action.run(PlanTask(id=1, type=PlanTaskType.ACTION_WORKFLOW, query="audit", department="Finance"), ctx)
    assert seen["dept"] == "Finance"


# ---------- Jira space list ----------

@pytest.mark.asyncio
async def test_list_spaces_live_then_fallback():
    with patch.object(type(jira_service), "is_configured", new=property(lambda self: True)), \
         patch.object(jira_service, "list_projects", new=AsyncMock(return_value=[{"key": "FNA", "name": "Finance"}, {"key": "OPS", "name": "Ops"}])):
        live = await jira_service.list_spaces(_user())
    assert live["source"] == "jira"
    assert [s["key"] for s in live["spaces"]] == ["FNA", "OPS"]
    assert "finance" in live["spaces"][0]["departments"]

    with patch.object(type(jira_service), "is_configured", new=property(lambda self: True)), \
         patch.object(jira_service, "list_projects", new=AsyncMock(side_effect=RuntimeError("HTTP 401"))):
        fallback = await jira_service.list_spaces(_user())
    assert fallback["source"] == "configured"
    assert {"ENG", "HRSD", "FNA"} <= {s["key"] for s in fallback["spaces"]}


@pytest.mark.asyncio
async def test_list_spaces_action_runs_through_the_lookup_route():
    from backend.services.executors import sql

    ctx = MagicMock()
    with patch.object(jira_service, "list_spaces", new=AsyncMock(return_value={"source": "jira", "spaces": [
        {"key": "FNA", "name": "Finance", "departments": ["finance"], "is_default": False, "can_read": True},
    ]})):
        out, _ = await sql.run(PlanTask(id=1, type=PlanTaskType.STRUCTURED_LOOKUP, query="spaces",
                                        tool_action=ToolAction.JIRA_LIST_PROJECTS), ctx)
    assert "FNA" in sql.render(out, executor_base.EvidenceBook())


# ---------- routing ----------

async def _route(message, decision):
    with patch(f"{LLM}.is_configured", return_value=True), \
         patch(f"{LLM}.generate_structured", new=AsyncMock(return_value=decision)):
        return await route_message(message, user_role="Admin")


@pytest.mark.asyncio
async def test_jira_spaces_kept_with_a_mention_and_moved_without():
    part = RouterPart(id=1, route=PlanTaskType.STRUCTURED_LOOKUP, query="list Jira spaces", tool_action=ToolAction.JIRA_LIST_PROJECTS)
    kept = await _route("@jira which spaces do you have", RouterDecision(parts=[part]))
    assert kept.plan.tasks[0].tool_action == ToolAction.JIRA_LIST_PROJECTS
    moved = await _route("which spaces do you have", RouterDecision(parts=[part]))
    assert moved.plan.tasks[0].type == PlanTaskType.INTERNAL_RAG


@pytest.mark.asyncio
async def test_router_cannot_write_answer_text():
    # The router has no reply field any more: a fact like "you have access to 3 spaces" can only
    # come from the GENERAL_KNOWLEDGE part, which gets the real tool facts.
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        RouterDecision.model_validate({"reply": "You have access to Engineering, Finance and Operations."})
    decision = RouterDecision(parts=[RouterPart(id=1, route=PlanTaskType.GENERAL_KNOWLEDGE, query="what are those 3 spaces")])
    result = await _route("what are those 3", decision)
    assert result.plan.tasks[0].type == PlanTaskType.GENERAL_KNOWLEDGE


# ---------- facts in the chat context ----------

@pytest.mark.asyncio
async def test_chat_context_lists_connector_facts():
    from backend.services.executors import general_knowledge as chat

    ctx = MagicMock()
    ctx.user = _user()
    with patch.object(type(jira_service), "is_configured", new=property(lambda self: True)):
        out, _ = await chat.run(PlanTask(id=1, type=PlanTaskType.GENERAL_KNOWLEDGE, query="what spaces"), ctx)
    assert "FNA" in out and "HRSD" in out
    assert "Never claim a tool, space or access that is not listed" in out
