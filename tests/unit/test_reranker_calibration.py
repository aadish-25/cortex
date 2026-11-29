"""
Regression tests for Issue 4: Per-model reranker threshold calibration,
loud fallback logging, English MiniLM primary selection, and telemetry propagation.

Tests fail before Fix 4 and pass after Fix 4.
"""
import logging
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.core.config import settings
from backend.models.chat import ExecutionPlan, PlanTask, PlanTaskType
from backend.models.enums import ClearanceLevel, Role
from backend.models.user import User
from backend.services.orchestration.dag_orchestrator import build_dag_trace
from backend.services.retrieval import reranker_service
from backend.services.retrieval.reranker_service import ConfidenceLevel, ScoredChunk
from backend.services.retrieval.retrieval_service import SearchResult, internal_knowledge_search


def test_default_reranker_is_english_minilm_for_deployment_ram():
    """Primary reranker must use cached lightweight English MiniLM rather than 1.11 GB multilingual Jina."""
    assert settings.RERANKER_MODEL == "Xenova/ms-marco-MiniLM-L-6-v2"


def test_per_model_thresholds_and_fallback_calibration(caplog):
    """Fallback to MiniLM must emit a loud alert and switch classify_confidence to MiniLM's calibrated thresholds."""
    assert hasattr(reranker_service, "get_confidence_thresholds")
    minilm_thresh = reranker_service.get_confidence_thresholds("Xenova/ms-marco-MiniLM-L-6-v2")
    jina_thresh = reranker_service.get_confidence_thresholds("jinaai/jina-reranker-v2-base-multilingual")
    assert minilm_thresh != jina_thresh
    assert minilm_thresh == (0.75, 0.25)
    assert jina_thresh == (0.70, 0.40)

    # Simulate Jina missing from cache -> loud fallback to MiniLM
    orig_instance = reranker_service._reranker_instance
    orig_model = getattr(reranker_service, "_active_reranker_model", None)
    reranker_service._reranker_instance = None
    reranker_service._active_reranker_model = None

    def fake_cross_encoder(model_name: str, local_files_only: bool = False):
        if "jina" in model_name and local_files_only:
            raise ValueError("not cached locally")
        inst = MagicMock()
        inst.model_name = model_name
        return inst

    try:
        with patch.object(settings, "RERANKER_MODEL", "jinaai/jina-reranker-v2-base-multilingual"), \
             patch("backend.services.retrieval.reranker_service.TextCrossEncoder", side_effect=fake_cross_encoder), \
             caplog.at_level(logging.WARNING):
            reranker_service.get_reranker()
            active = reranker_service.get_active_reranker_model()
            assert active == "Xenova/ms-marco-MiniLM-L-6-v2"
            # Under MiniLM (0.75, 0.25), 0.72 is FUZZY (whereas under Jina 0.70/0.40 it was HIGH)
            assert reranker_service.classify_confidence(0.72) == ConfidenceLevel.FUZZY
            # And 0.30 is FUZZY rather than prematurely rejected as LOW
            assert reranker_service.classify_confidence(0.30) == ConfidenceLevel.FUZZY
            assert any(
                "Xenova/ms-marco-MiniLM-L-6-v2" in rec.message and rec.levelno >= logging.WARNING
                for rec in caplog.records
            )
    finally:
        reranker_service._reranker_instance = orig_instance
        reranker_service._active_reranker_model = orig_model


@pytest.mark.asyncio
async def test_retrieval_and_dag_trace_record_reranker_model_and_crag_upgrade():
    """SearchResult and build_dag_trace must record active reranker_model and CRAG upgrades to HIGH."""
    user = User(
        username="u_tel",
        email="aadishpcs@gmail.com",
        hashed_password="x",
        role=Role.EMPLOYEE,
        department="Engineering",
        clearance_level=ClearanceLevel.INTERNAL,
    )
    hit = MagicMock()
    hit.id = "pt-1"
    hit.payload = {
        "document_id": "doc-1",
        "version": 1,
        "text": "Meal allowance Rs 2500.",
        "citation": "[Travel Policy]",
        "section": "Meals",
        "department": "Engineering",
        "clearance_level": "Internal",
    }

    orig_instance = reranker_service._reranker_instance
    orig_model = reranker_service._active_reranker_model
    try:
        with patch("backend.services.retrieval.retrieval_service.execute_hybrid_search", new=AsyncMock(return_value=([hit], [hit]))), \
             patch("backend.services.retrieval.reranker_service.TextCrossEncoder", return_value=MagicMock()), \
             patch("backend.services.retrieval.retrieval_service.rerank_chunks") as mock_rerank:
            reranker_service._reranker_instance = MagicMock()
            reranker_service._active_reranker_model = "Xenova/ms-marco-MiniLM-L-6-v2"
            mock_rerank.return_value = [
                ScoredChunk(
                    chunk_id="pt-1",
                    text="Meal allowance Rs 2500.",
                    citation="[Travel Policy]",
                    section="Meals",
                    department="Engineering",
                    clearance_level="Internal",
                    score=0.95,
                    payload={},
                )
            ]
            res = await internal_knowledge_search(client=MagicMock(), user=user, query="meal cap")
    finally:
        reranker_service._reranker_instance = orig_instance
        reranker_service._active_reranker_model = orig_model

    assert res.reranker_model == "Xenova/ms-marco-MiniLM-L-6-v2"

    # Simulate CRAG upgrading confidence to HIGH while crag_latency_ms > 0
    upgraded_res = SearchResult(
        query="meal cap",
        confidence=ConfidenceLevel.HIGH,
        chunks=res.chunks,
        top_score=0.95,
        rerank_latency_ms=10.0,
        crag_latency_ms=55.0,
        reranker_model="Xenova/ms-marco-MiniLM-L-6-v2",
    )
    plan = ExecutionPlan(
        original_query="meal cap",
        tasks=[PlanTask(id=1, type=PlanTaskType.INTERNAL_RAG, query="meal cap")],
    )
    trace = build_dag_trace(
        query="meal cap",
        plan=plan,
        task_outputs={1: upgraded_res},
        task_latencies={1: 80.0},
        overall_confidence=ConfidenceLevel.HIGH,
        stage_latencies={"reranker": 10.0, "crag_recovery": 55.0},
    )
    assert trace["reranker_model"] == "Xenova/ms-marco-MiniLM-L-6-v2"
    assert trace["node_details"]["reranker"]["model"] == "Xenova/ms-marco-MiniLM-L-6-v2"
    assert "crag_recovery" in trace["executed_node_ids"]
    assert trace["node_details"]["internal_rag"]["latency_ms"] == 15.0
