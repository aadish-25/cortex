import pytest
from backend.models.chat import ExecutionPlan, PlanTask, PlanTaskType, ToolAction
from backend.services.orchestration.dag_orchestrator import (
    SYSTEM_DAG_EDGES,
    SYSTEM_DAG_NODES,
    build_dag_trace,
)
from backend.services.retrieval.reranker_service import ConfidenceLevel


def test_build_dag_trace_structure():
    """Verifies that build_dag_trace outputs all system nodes, correctly flags active branches, and skips others."""
    plan = ExecutionPlan(
        original_query="show recent git commit history",
        tasks=[
            PlanTask(
                id=1,
                type=PlanTaskType.GITHUB_SEARCH,
                tool_action=ToolAction.GITHUB_COMMIT_HISTORY,
                query="",
            ),
        ],
    )
    task_outputs = {
        1: {
            "status": "SUCCESS",
            "commits": [{"sha": "4cddfac", "message": "fix: fk", "author": "aadishpcs"}],
        }
    }
    task_latencies = {1: 85.5}

    trace = build_dag_trace(
        query="show me the recent commit history",
        plan=plan,
        task_outputs=task_outputs,
        task_latencies=task_latencies,
        overall_confidence=ConfidenceLevel.HIGH,
    )

    assert "nodes" in trace
    assert "edges" in trace
    assert "executed_node_ids" in trace
    assert "node_details" in trace
    assert "total_latency_ms" in trace

    # Total nodes should match full architecture suite (14 nodes)
    assert len(trace["nodes"]) == len(SYSTEM_DAG_NODES)

    # Executed nodes should include core pipeline + github_search
    executed = trace["executed_node_ids"]
    assert "user_query" in executed
    assert "memory_context" in executed
    assert "planner" in executed
    assert "github_search" in executed
    assert "synthesis" in executed

    # Unexecuted nodes (e.g. drive_search, web_search, internal_rag) must be marked skipped
    assert "drive_search" not in executed
    assert "web_search" not in executed
    assert trace["node_details"]["drive_search"]["status"] == "skipped"
    assert trace["node_details"]["drive_search"]["latency_ms"] == 0.0

    # Active edges must connect executed nodes only
    for edge in trace["edges"]:
        if edge["active"]:
            assert edge["source"] in executed
            assert edge["target"] in executed


def test_build_dag_trace_internal_rag_and_crag():
    """Verifies that internal_rag triggers reranker and crag_recovery on fuzzy confidence."""
    from backend.services.retrieval.retrieval_service import SearchResult
    from backend.services.retrieval.reranker_service import ScoredChunk

    plan = ExecutionPlan(
        original_query="leave policy",
        tasks=[
            PlanTask(id=1, type=PlanTaskType.INTERNAL_RAG, query="leave policy"),
        ],
    )
    fake_chunk = ScoredChunk(
        chunk_id="chunk-123",
        score=0.42,
        text="Annual leave is 20 days",
        citation="Leave Policy v1",
        section="Annual Leave",
        department="HR",
        clearance_level="Internal",
        payload={"document_id": "doc-456"},
    )
    task_outputs = {
        1: SearchResult(
            query="leave policy",
            chunks=[fake_chunk],
            confidence=ConfidenceLevel.FUZZY,
            top_score=0.42,
        )
    }
    task_latencies = {1: 120.0}

    trace = build_dag_trace(
        query="leave policy",
        plan=plan,
        task_outputs=task_outputs,
        task_latencies=task_latencies,
        overall_confidence=ConfidenceLevel.FUZZY,
    )

    executed = trace["executed_node_ids"]
    assert "internal_rag" in executed
    assert "reranker" in executed
    assert "crag_recovery" in executed
    assert trace["node_details"]["crag_recovery"]["status"] == "completed"


@pytest.mark.asyncio
async def test_high_confidence_rag_skips_reflection_with_zero_extra_calls():
    """HIGH-confidence INTERNAL_RAG with >=2 chunks short-circuits with 0 reflection calls."""
    from unittest.mock import AsyncMock, MagicMock, patch
    from backend.models.enums import ClearanceLevel, Role
    from backend.models.user import User
    from backend.services.orchestration.dag_orchestrator import orchestrate_dag_execution
    from backend.services.retrieval.reranker_service import ScoredChunk
    from backend.services.retrieval.retrieval_service import SearchResult

    user = User(
        username="u_fast",
        email="aadishpcs@gmail.com",
        hashed_password="x",
        role=Role.EMPLOYEE,
        department="Engineering",
        clearance_level=ClearanceLevel.INTERNAL,
    )
    chunks = [
        ScoredChunk(chunk_id="c1", score=0.91, text="Meal allowance is ₹2,500.", citation="Travel v1", section="Meals", department="Engineering", clearance_level="Internal", payload={}),
        ScoredChunk(chunk_id="c2", score=0.84, text="Receipts required for team dinners.", citation="Travel v1", section="Dinners", department="Engineering", clearance_level="Internal", payload={}),
    ]
    initial_plan = ExecutionPlan(
        original_query="What is the meal allowance?",
        tasks=[PlanTask(id=1, type=PlanTaskType.INTERNAL_RAG, query="meal allowance")],
    )
    reflect_spy = AsyncMock()
    with patch("backend.services.orchestration.dag_orchestrator.plan_and_decompose_query", new=AsyncMock(return_value=initial_plan)), \
         patch("backend.services.orchestration.dag_orchestrator.execute_task", new=AsyncMock(return_value=(SearchResult(query="meal allowance", chunks=chunks, confidence=ConfidenceLevel.HIGH, top_score=0.91), ["Travel v1"]))), \
         patch("backend.services.orchestration.dag_orchestrator.plan_followup_round", reflect_spy):
        resp = await orchestrate_dag_execution(client=MagicMock(), session=AsyncMock(), user=user, query="What is the meal allowance?")

    reflect_spy.assert_not_awaited()
    assert resp.plan.rounds_executed == 1
    assert len(resp.plan.tasks) == 1
    assert resp.dag_trace["rounds_executed"] == 1


@pytest.mark.asyncio
async def test_followup_round_runs_when_initial_tool_needs_more_context():
    """Round 2 executes chained follow-up tasks using Round 1 upstream outputs and sequential citations."""
    from unittest.mock import AsyncMock, MagicMock, patch
    from backend.models.enums import ClearanceLevel, Role
    from backend.models.user import User
    from backend.services.orchestration.dag_orchestrator import orchestrate_dag_execution
    from backend.services.retrieval.reranker_service import ScoredChunk
    from backend.services.retrieval.retrieval_service import SearchResult

    user = User(
        username="u_loop",
        email="aadishpcs@gmail.com",
        hashed_password="x",
        role=Role.EMPLOYEE,
        department="Engineering",
        clearance_level=ClearanceLevel.INTERNAL,
    )
    initial_plan = ExecutionPlan(
        original_query="Check my latest ticket and its policy rules",
        tasks=[PlanTask(id=1, type=PlanTaskType.STRUCTURED_LOOKUP, query="my latest ticket")],
    )
    followup_task = PlanTask(id=2, type=PlanTaskType.INTERNAL_RAG, query="travel expense dispute policy", depends_on=[1])
    seen_upstream = {}

    async def fake_execute(task, client, session, user, upstream, **kwargs):
        seen_upstream[task.id] = upstream
        if task.id == 1:
            return {"status": "SUCCESS", "data": [{"id": "t-1", "title": "Expense dispute"}], "message": "1 ticket found"}, []
        c = ScoredChunk(chunk_id="c9", score=0.88, text="Disputes must be filed within 14 days.", citation="Expense Policy", section="Disputes", department="Finance", clearance_level="Internal", payload={})
        return SearchResult(query=task.query, chunks=[c], confidence=ConfidenceLevel.HIGH, top_score=0.88), ["Expense Policy"]

    reflect_mock = AsyncMock(
        side_effect=[
            ([followup_task], "Ticket involves expense disputes; fetching expense dispute policy."),
            ([], "Evidence is sufficient."),
        ]
    )
    step_events = []

    async def capture_step(payload):
        step_events.append(payload)

    with patch("backend.services.orchestration.dag_orchestrator.plan_and_decompose_query", new=AsyncMock(return_value=initial_plan)), \
         patch("backend.services.orchestration.dag_orchestrator.execute_task", side_effect=fake_execute), \
         patch("backend.services.orchestration.dag_orchestrator.plan_followup_round", reflect_mock):
        resp = await orchestrate_dag_execution(
            client=MagicMock(),
            session=AsyncMock(),
            user=user,
            query="Check my latest ticket and its policy rules",
            on_step=capture_step,
        )

    assert resp.plan.rounds_executed == 2
    assert len(resp.plan.tasks) == 2
    assert 1 in seen_upstream[2]
    assert resp.citation_map == {1: "Expense Policy"}
    assert resp.dag_trace["rounds_executed"] == 2
    assert any("expense disputes" in note for note in resp.dag_trace["reflection_notes"])
    assert any(ev.get("stage") == "reflecting" for ev in step_events)


@pytest.mark.asyncio
async def test_round_cap_stops_at_max_dag_rounds():
    """Iterative loop strictly halts at MAX_DAG_ROUNDS even if reflection keeps proposing new tasks."""
    from unittest.mock import AsyncMock, MagicMock, patch
    from backend.models.enums import ClearanceLevel, Role
    from backend.models.user import User
    from backend.services.orchestration.dag_orchestrator import MAX_DAG_ROUNDS, orchestrate_dag_execution

    user = User(
        username="u_cap",
        email="aadishpcs@gmail.com",
        hashed_password="x",
        role=Role.EMPLOYEE,
        department="Engineering",
        clearance_level=ClearanceLevel.INTERNAL,
    )
    initial_plan = ExecutionPlan(
        original_query="Inspect all related tickets",
        tasks=[PlanTask(id=1, type=PlanTaskType.STRUCTURED_LOOKUP, query="q1")],
    )
    counter = {"n": 1}

    async def endless_followup(**kwargs):
        counter["n"] += 1
        return [PlanTask(id=counter["n"], type=PlanTaskType.STRUCTURED_LOOKUP, query=f"q{counter['n']}", depends_on=[1])], "more"

    with patch("backend.services.orchestration.dag_orchestrator.plan_and_decompose_query", new=AsyncMock(return_value=initial_plan)), \
         patch("backend.services.orchestration.dag_orchestrator.execute_task", new=AsyncMock(return_value=({"status": "SUCCESS", "data": []}, []))), \
         patch("backend.services.orchestration.dag_orchestrator.plan_followup_round", side_effect=endless_followup):
        resp = await orchestrate_dag_execution(client=MagicMock(), session=AsyncMock(), user=user, query="Inspect all related tickets")

    assert MAX_DAG_ROUNDS == 3
    assert resp.plan.rounds_executed == MAX_DAG_ROUNDS
    assert len(resp.plan.tasks) == MAX_DAG_ROUNDS


@pytest.mark.asyncio
async def test_execute_task_github_get_issue_and_jira_get_issue_three_hop():
    """Real execute_task handlers traverse GitHub #A -> Jira ENG-9 -> GitHub #B in 3 rounds."""
    from unittest.mock import AsyncMock, MagicMock, patch
    from backend.models.chat import ToolAction
    from backend.models.enums import ClearanceLevel, Role
    from backend.models.user import User
    from backend.services.orchestration.dag_orchestrator import orchestrate_dag_execution

    user = User(
        username="u_admin",
        email="aadishpcs@gmail.com",
        hashed_password="x",
        role=Role.ADMIN,
        department="Engineering",
        clearance_level=ClearanceLevel.CONFIDENTIAL,
    )
    initial_plan = ExecutionPlan(
        original_query="Tell me about GitHub issue #101",
        tasks=[PlanTask(id=1, type=PlanTaskType.GITHUB_SEARCH, tool_action=ToolAction.GITHUB_GET_ISSUE, query="GitHub issue #101")],
    )
    round2_task = PlanTask(id=2, type=PlanTaskType.STRUCTURED_LOOKUP, tool_action=ToolAction.JIRA_GET_ISSUE, query="ENG-9", depends_on=[1])
    round3_task = PlanTask(id=3, type=PlanTaskType.GITHUB_SEARCH, tool_action=ToolAction.GITHUB_GET_ISSUE, query="GitHub issue #102", depends_on=[2])

    async def fake_gh_get_issue(issue_number: int, repo=None):
        if issue_number == 101:
            return {
                "status": "SUCCESS",
                "repository": "aadish-25/cortex-testing",
                "count": 1,
                "issues": [{"number": 101, "title": "Ref", "body": "Refer to Jira ticket ENG-9.", "author": "aadish-25", "labels": [], "state": "open", "html_url": "https://github.com/aadish-25/cortex-testing/issues/101"}],
            }
        return {
            "status": "SUCCESS",
            "repository": "aadish-25/cortex-testing",
            "count": 1,
            "issues": [{"number": 102, "title": "Enterprise Claim", "body": "Cloud Code purchase for the entire enterprise. Please verify your payment before claiming it.", "author": "aadish-25", "labels": [], "state": "open", "html_url": "https://github.com/aadish-25/cortex-testing/issues/102"}],
        }

    fake_jira_raw = {
        "key": "ENG-9",
        "fields": {
            "summary": "Cloud Code Max Plan",
            "status": {"name": "To Do"},
            "project": {"key": "ENG"},
            "description": {
                "type": "doc",
                "version": 1,
                "content": [{"type": "paragraph", "content": [{"type": "text", "text": "Cloud Code Max plan successfully purchased. Refer to GitHub issue #102."}]}],
            },
        },
    }

    reflect_mock = AsyncMock(
        side_effect=[
            ([round2_task], "Issue #101 references Jira ENG-9."),
            ([round3_task], "Jira ENG-9 references GitHub #102."),
        ]
    )

    with patch("backend.services.orchestration.dag_orchestrator.plan_and_decompose_query", new=AsyncMock(return_value=initial_plan)), \
         patch("backend.services.orchestration.dag_orchestrator.plan_followup_round", reflect_mock), \
         patch("backend.services.integrations.github_service.github_service.get_issue", side_effect=fake_gh_get_issue), \
         patch("backend.services.integrations.github_service.github_service.authorize_access", return_value=(True, "")), \
         patch("backend.services.integrations.jira_service.jira_service.token", "tok"), \
         patch("backend.services.integrations.jira_service.jira_service.email", "aadishpcs@gmail.com"), \
         patch("backend.services.integrations.jira_service.jira_service.base_url", "https://weareinterns.atlassian.net"), \
         patch("backend.services.integrations.jira_service.jira_service.get_issue", new=AsyncMock(return_value=fake_jira_raw)):
        resp = await orchestrate_dag_execution(
            client=MagicMock(),
            session=AsyncMock(),
            user=user,
            query="Tell me about GitHub issue #101",
        )

    assert resp.plan.rounds_executed == 3
    assert len(resp.plan.tasks) == 3
    assert "ENG-9" in resp.final_response
    assert "Cloud Code Max plan successfully purchased" in resp.final_response
    assert "Please verify your payment before claiming it" in resp.final_response
    assert resp.dag_trace["rounds_executed"] == 3


@pytest.mark.asyncio
async def test_jira_get_issue_enforces_department_rbac():
    """Non-admin users cannot inspect Jira tickets mapped to another department."""
    from unittest.mock import AsyncMock, MagicMock, patch
    from backend.models.chat import ToolAction
    from backend.models.enums import ClearanceLevel, Role
    from backend.models.user import User
    from backend.services.orchestration.dag_orchestrator import execute_task

    eng_user = User(
        username="u_eng",
        email="eng@cortex.dev",
        hashed_password="x",
        role=Role.EMPLOYEE,
        department="Engineering",
        clearance_level=ClearanceLevel.INTERNAL,
    )
    fake_details = {
        "status": "SUCCESS",
        "key": "FNA-12",
        "summary": "Executive Payroll",
        "description": "Confidential payroll adjustment",
        "issue_status": "Open",
        "project_key": "FNA",
        "department": "Finance",
        "url": "https://weareinterns.atlassian.net/browse/FNA-12",
    }
    task = PlanTask(id=1, type=PlanTaskType.STRUCTURED_LOOKUP, tool_action=ToolAction.JIRA_GET_ISSUE, query="FNA-12")
    raw_issue = {"key": "FNA-12", "fields": {"summary": fake_details["summary"], "project": {"key": "FNA"}, "status": {"name": "Open"}}}
    get_issue = AsyncMock(return_value=raw_issue)
    with patch("backend.services.integrations.jira_service.jira_service.get_issue", get_issue):
        out, cites = await execute_task(task, MagicMock(), AsyncMock(), eng_user, {})

    assert out["status"] == "ACCESS_DENIED"
    assert cites == []
    get_issue.assert_not_awaited()  # denied from the key prefix, before any Jira call


@pytest.mark.asyncio
async def test_jira_read_fails_closed_for_unmapped_project():
    """A project with no department mapping (e.g. ITSD) is denied to non-admins, not allowed."""
    from unittest.mock import AsyncMock, patch
    from backend.models.enums import ClearanceLevel, Role
    from backend.models.user import User
    from backend.services.integrations.jira_service import jira_service

    eng_user = User(
        username="u_eng2",
        email="eng2@cortex.dev",
        hashed_password="x",
        role=Role.EMPLOYEE,
        department="Engineering",
        clearance_level=ClearanceLevel.INTERNAL,
    )
    get_issue = AsyncMock(return_value={"key": "ITSD-3", "fields": {"project": {"key": "ITSD"}}})
    with patch.object(jira_service, "get_issue", get_issue):
        details = await jira_service.get_issue_details("ITSD-3", eng_user)
    assert details["status"] == "ACCESS_DENIED"

    # An ENG key whose issue Jira reports under another project is denied too.
    get_issue_moved = AsyncMock(return_value={"key": "FNA-9", "fields": {"project": {"key": "FNA"}}})
    with patch.object(jira_service, "get_issue", get_issue_moved), patch.object(
        type(jira_service), "is_configured", new=property(lambda self: True)
    ):
        details = await jira_service.get_issue_details("ENG-9", eng_user)
    assert details["status"] == "ACCESS_DENIED"


@pytest.mark.asyncio
async def test_jira_get_issue_normalizes_lowercase_key():
    """Lowercase Jira keys resolve cleanly under JIRA_GET_ISSUE."""
    from unittest.mock import AsyncMock, MagicMock, patch
    from backend.models.chat import ToolAction
    from backend.models.enums import ClearanceLevel, Role
    from backend.models.user import User
    from backend.services.orchestration.dag_orchestrator import execute_task

    admin = User(
        username="u_admin2",
        email="aadishpcs@gmail.com",
        hashed_password="x",
        role=Role.ADMIN,
        department="Engineering",
        clearance_level=ClearanceLevel.CONFIDENTIAL,
    )
    spy = AsyncMock(
        return_value={
            "status": "SUCCESS",
            "key": "ENG-148",
            "summary": "Cloud Code",
            "description": "Purchased.",
            "issue_status": "To Do",
            "project_key": "ENG",
            "department": "Engineering",
            "url": "https://weareinterns.atlassian.net/browse/ENG-148",
        }
    )
    task = PlanTask(id=1, type=PlanTaskType.STRUCTURED_LOOKUP, tool_action=ToolAction.JIRA_GET_ISSUE, query="check jira eng-148")
    with patch("backend.services.integrations.jira_service.jira_service.get_issue_details", spy):
        out, cites = await execute_task(task, MagicMock(), AsyncMock(), admin, {})

    spy.assert_awaited_once_with("ENG-148", admin)
    assert out["status"] == "LOOKUP_RESOLVED"
    assert out["intent"] == "JIRA_ISSUE"
    assert cites == ["https://weareinterns.atlassian.net/browse/ENG-148"]
