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
from backend.services.retrieval import reranker_service
from backend.services.retrieval.reranker_service import ConfidenceLevel, ScoredChunk
from backend.services.retrieval.retrieval_service import SearchResult, internal_knowledge_search


def test_default_reranker_is_english_minilm_for_deployment_ram():
    """Primary reranker must use cached lightweight English MiniLM."""
    assert settings.RERANKER_MODEL == "Xenova/ms-marco-MiniLM-L-6-v2"


def test_per_model_thresholds_and_fallback_calibration(caplog):
    """Uncached custom model fallback to MiniLM must emit a loud alert and apply MiniLM's calibrated thresholds."""
    assert hasattr(reranker_service, "get_confidence_thresholds")
    minilm_thresh = reranker_service.get_confidence_thresholds("Xenova/ms-marco-MiniLM-L-6-v2")
    assert minilm_thresh == (0.75, 0.25)

    # Simulate an uncached custom model -> loud fallback to cached MiniLM
    orig_instance = reranker_service._reranker_instance
    orig_model = getattr(reranker_service, "_active_reranker_model", None)
    reranker_service._reranker_instance = None
    reranker_service._active_reranker_model = None

    def fake_cross_encoder(
        model_name: str,
        local_files_only: bool = False,
        threads: int | None = None,
        extra_session_options: dict[str, str] | None = None,
    ):
        if "uncached-custom" in model_name and local_files_only:
            raise ValueError("not cached locally")
        inst = MagicMock()
        inst.model_name = model_name
        return inst

    try:
        with patch.object(settings, "RERANKER_MODEL", "custom/uncached-custom-reranker"), \
             patch("backend.services.retrieval.reranker_service.TextCrossEncoder", side_effect=fake_cross_encoder), \
             caplog.at_level(logging.WARNING):
            reranker_service.get_reranker()
            active = reranker_service.get_active_reranker_model()
            assert active == "Xenova/ms-marco-MiniLM-L-6-v2"
            assert reranker_service.classify_confidence(0.72) == ConfidenceLevel.FUZZY
            assert reranker_service.classify_confidence(0.30) == ConfidenceLevel.FUZZY
            assert any(
                "Xenova/ms-marco-MiniLM-L-6-v2" in rec.message and rec.levelno >= logging.WARNING
                for rec in caplog.records
            )
    finally:
        reranker_service._reranker_instance = orig_instance
        reranker_service._active_reranker_model = orig_model


@pytest.mark.asyncio
async def test_retrieval_records_reranker_model():
    """SearchResult records the active reranker model (shown in the debug trace)."""
    user = User(
        name="Test User", job_title="Tester",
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
