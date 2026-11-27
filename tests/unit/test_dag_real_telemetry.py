"""
Unit tests for real monotonic timer telemetry in build_dag_trace (Task 6).
Tests verify:
  1. Hardcoded mock latencies (2.0, 15.0, 48.0, 185.0, 32.0, 50.0) are no longer used
  2. Real measured stage_latencies are propagated verbatim into node_details and total_latency_ms
  3. SearchResult.rerank_latency_ms and crag_latency_ms flow to reranker and crag_recovery nodes
"""
from backend.models.chat import ExecutionPlan, PlanTask, PlanTaskType
from backend.services.orchestration.dag_orchestrator import build_dag_trace
from backend.services.retrieval.reranker_service import ConfidenceLevel, ScoredChunk
from backend.services.retrieval.retrieval_service import SearchResult


class TestDagRealTelemetry:
    """Tests for real perf_counter-based latency telemetry in DAG trace."""

    def test_no_hardcoded_mock_latencies_in_build_dag_trace(self):
        """
        With explicit real stage_latencies supplied, build_dag_trace must use those
        exact measurements rather than the previously hardcoded mock constants.
        """
        plan = ExecutionPlan(
            original_query="What is the travel reimbursement policy?",
            tasks=[
                PlanTask(
                    id=1,
                    type=PlanTaskType.INTERNAL_RAG,
                    query="travel reimbursement policy",
                )
            ],
        )
        chunk = ScoredChunk(
            chunk_id="c1",
            text="Meals are capped at Rs 2,500 per day.",
            citation="[Travel Policy, p. 2]",
            section="Meals",
            department="Finance",
            clearance_level="Internal",
            score=0.88,
            payload={},
        )
        search_res = SearchResult(
            query="travel reimbursement policy",
            confidence=ConfidenceLevel.FUZZY,
            chunks=[chunk],
            top_score=0.88,
            rerank_latency_ms=14.37,
            crag_latency_ms=61.42,
        )
        stage_latencies = {
            "user_query": 0.45,
            "memory_context": 9.12,
            "planner": 73.84,
            "synthesis": 412.55,
            "reranker": 14.37,
            "crag_recovery": 61.42,
        }

        trace = build_dag_trace(
            query="What is the travel reimbursement policy?",
            plan=plan,
            task_outputs={1: search_res},
            task_latencies={1: 91.23},
            overall_confidence=ConfidenceLevel.FUZZY,
            stage_latencies=stage_latencies,
        )

        details = trace["node_details"]
        assert details["user_query"]["latency_ms"] == 0.45
        assert details["memory_context"]["latency_ms"] == 9.12
        assert details["planner"]["latency_ms"] == 73.84
        assert details["synthesis"]["latency_ms"] == 412.55
        # internal_rag excludes reranker (14.37) and crag_recovery (61.42) so total isn't double-counted
        assert details["internal_rag"]["latency_ms"] == 15.44
        assert details["reranker"]["latency_ms"] == 14.37
        assert details["crag_recovery"]["latency_ms"] == 61.42

        expected_total = round(0.45 + 9.12 + 73.84 + 412.55 + 15.44 + 14.37 + 61.42, 2)
        assert round(trace["total_latency_ms"], 2) == expected_total

    def test_omitted_stage_latencies_default_to_zero_not_magic_constants(self):
        """When stage_latencies is omitted, nodes use 0.0 (not hardcoded 2.0/15.0/48.0/185.0)."""
        plan = ExecutionPlan(
            original_query="hi",
            tasks=[PlanTask(id=1, type=PlanTaskType.DIRECT_CHAT, query="hi")],
        )
        trace = build_dag_trace(
            query="hi",
            plan=plan,
            task_outputs={1: "hello"},
            task_latencies={1: 3.5},
            overall_confidence=ConfidenceLevel.HIGH,
        )
        details = trace["node_details"]
        assert details["user_query"]["latency_ms"] == 0.0
        assert details["memory_context"]["latency_ms"] == 0.0
        assert details["planner"]["latency_ms"] == 0.0
        assert details["synthesis"]["latency_ms"] == 0.0
        assert details["direct_chat"]["latency_ms"] == 3.5
