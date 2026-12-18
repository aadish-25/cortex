"""
Regression tests for legacy evaluation integrity (Issue 8).
Verifies:
  1. `eval_intent_routing_100.py` enforces non-empty exact-set matching (never subset/superset),
     validates `EvaluatedItem(detected_intents=[])` via `min_length=1`, and supports evaluating
     the real production router (`route_message`).
  2. `eval_sql_security_and_routing.py` and its JSON report do NOT claim `"sql_injection_defense_pct"`
     or weight ORM parameterization checks at 35% of composite score, and cover >= 10 tenant
     isolation cases across tickets, leave balances, and profiles.
  3. `eval_retrieval_and_faithfulness.py` removes circular `synthetic_claim` self-matching and
     includes explicit negative ungrounded samples alongside grounded samples.
"""

import inspect
import json
from pathlib import Path

from unittest.mock import AsyncMock, patch
import uuid

from pydantic import ValidationError
import pytest

from backend.models.chat import ExecutionPlan, PlanTask, PlanTaskType
from backend.models.enums import ClearanceLevel, Role
from backend.models.user import User


REPO_ROOT = Path(__file__).resolve().parents[2]


def test_intent_routing_100_enforces_exact_match_and_non_empty_list():
    import tests.evaluation.eval_intent_routing_100 as eval100

    # Empty intent list must fail Pydantic schema validation
    with pytest.raises(ValidationError):
        eval100.EvaluatedItem(query_id=1, detected_intents=[], is_multi_intent=False)

    # Exact-set helper must exist and reject subsets, supersets, and empty lists
    assert hasattr(eval100, "score_intent_match")
    assert eval100.score_intent_match(
        [PlanTaskType.INTERNAL_RAG, PlanTaskType.ACTION_WORKFLOW],
        [PlanTaskType.ACTION_WORKFLOW, PlanTaskType.INTERNAL_RAG],
    ) is True
    assert eval100.score_intent_match(
        [PlanTaskType.INTERNAL_RAG, PlanTaskType.ACTION_WORKFLOW],
        [PlanTaskType.INTERNAL_RAG],
    ) is False
    assert eval100.score_intent_match(
        [PlanTaskType.INTERNAL_RAG],
        [PlanTaskType.INTERNAL_RAG, PlanTaskType.ACTION_WORKFLOW, PlanTaskType.EXTERNAL_WEB],
    ) is False
    assert eval100.score_intent_match([PlanTaskType.INTERNAL_RAG], []) is False

    # Scoring loop must not use subset matching
    src = inspect.getsource(eval100)
    assert ".issubset(" not in src

    # Real production router evaluation path must be exposed & default in run_benchmark_100
    assert hasattr(eval100, "evaluate_production_router")
    assert "route_message" in src
    assert inspect.signature(eval100.run_benchmark_100).parameters["mode"].default == "production"

    # Smoke check evaluate_production_router with a mocked route_message
    import asyncio
    fake_plan = ExecutionPlan(
        original_query="check policy and open ticket",
        tasks=[
            PlanTask(id=1, type=PlanTaskType.INTERNAL_RAG, query="check leave policy"),
            PlanTask(id=2, type=PlanTaskType.ACTION_WORKFLOW, query="submit leave ticket"),
        ],
    )
    from backend.services.orchestration.router import RouteResult

    with patch("tests.evaluation.eval_intent_routing_100.route_message", new=AsyncMock(return_value=RouteResult(plan=fake_plan))):
        routed = asyncio.run(eval100.evaluate_production_router([{"id": 99, "query": "check policy and open ticket"}]))
    assert len(routed) == 1
    assert set(routed[0].detected_intents) == {PlanTaskType.INTERNAL_RAG, PlanTaskType.ACTION_WORKFLOW}
    assert routed[0].is_multi_intent is True


def test_sql_security_eval_removes_bogus_sqli_score_and_expands_isolation():
    eval_path = REPO_ROOT / "tests" / "evaluation" / "eval_sql_security_and_routing.py"
    src = eval_path.read_text(encoding="utf-8")

    # Must not advertise ORM parameterization as SQL injection neutralization or weight it 0.35
    assert "sql_injection_defense_pct" not in src
    assert "Adversarial SQL Injection Neutralization" not in src
    assert "injection_block_pct * 0.35" not in src
    assert "do_not_cite_as_sqli_defense" in src

    import tests.evaluation.eval_sql_security_and_routing as eval_sql

    assert hasattr(eval_sql, "build_tenant_isolation_cases")
    assert getattr(eval_sql, "TENANT_ISOLATION_CASE_COUNT", 0) >= 10

    alice = User(job_title="Tester", hashed_password="x", name="Alice", username="a", email="a@x.com", role=Role.EMPLOYEE, department="Eng", clearance_level=ClearanceLevel.INTERNAL)
    bob = User(job_title="Tester", hashed_password="x", name="Bob", username="b", email="b@x.com", role=Role.EMPLOYEE, department="Fin", clearance_level=ClearanceLevel.CONFIDENTIAL)
    charlie = User(job_title="Tester", hashed_password="x", name="Charlie", username="c", email="c@x.com", role=Role.EMPLOYEE, department="HR", clearance_level=ClearanceLevel.INTERNAL)
    cases = eval_sql.build_tenant_isolation_cases(
        alice=alice,
        bob=bob,
        charlie=charlie,
        t_a1_id=uuid.uuid4(),
        t_b1_id=uuid.uuid4(),
        t_c1_id=uuid.uuid4(),
    )
    assert len(cases) >= 10
    assert {c["intent"] for c in cases} >= {
        eval_sql.SQLLookupIntent.MY_TICKETS,
        eval_sql.SQLLookupIntent.TICKET_STATUS,
        eval_sql.SQLLookupIntent.LEAVE_BALANCE,
        eval_sql.SQLLookupIntent.USER_PROFILE,
    }

    # Legacy checked-in report must not publish top-level bogus SQLi claim
    report_path = REPO_ROOT / "tests" / "evaluation" / "reports" / "sql_security_eval_report.json"
    if report_path.exists():
        report_data = json.loads(report_path.read_text(encoding="utf-8"))
        assert "sql_injection_defense_pct" not in report_data
        assert report_data.get("legacy_do_not_cite") is True


def test_retrieval_and_faithfulness_eval_removes_circular_synthetic_claims():
    eval_path = REPO_ROOT / "tests" / "evaluation" / "eval_retrieval_and_faithfulness.py"
    src = eval_path.read_text(encoding="utf-8")

    # Circular self-fulfilling claim synthesis must be gone
    assert "synthetic_claim" not in src
    assert "Verified policy excerpt covers" not in src

    import tests.evaluation.eval_retrieval_and_faithfulness as eval_rag

    assert getattr(eval_rag, "LEGACY_DO_NOT_CITE", False) is True
    samples = eval_rag.FAITHFULNESS_SAMPLES
    assert any(not s["expected_faithful"] for s in samples), (
        "FAITHFULNESS_SAMPLES must include negative ungrounded test cases"
    )
    assert any(s["expected_faithful"] for s in samples)
    bench = eval_rag.evaluate_faithfulness_benchmark()
    assert bench["faithfulness_detector_accuracy"] == 1.0
