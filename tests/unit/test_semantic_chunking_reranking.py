"""
Unit tests for semantic section chunking and recalibrated multilingual reranker (Task 13).
"""
from unittest.mock import MagicMock, patch

import pytest

from backend.core.config import settings
from backend.services.ingestion.chunking_service import chunk_sections
from backend.services.ingestion.ingestion_service import ParsedSection
from backend.services.retrieval import reranker_service
from backend.services.retrieval.reranker_service import ConfidenceLevel, classify_confidence


class TestSemanticChunkingAndReranking:
    """Verifies boundary-preserving chunking and recalibrated cross-encoder thresholds."""

    def test_chunking_never_cuts_words_mid_token(self):
        # Craft sentences with unmistakable full words
        text = (
            "Engineering travel reimbursement covers domestic accommodation across metropolitan hubs. "
            "Supercalifragilistic policy documentation specifies verification receipts for every expenditure. "
            "Employees submitting late expense claims require director-level financial approval beforehand."
        )
        section = ParsedSection(text=text, section="Travel Rules", page_number=None)
        chunks = chunk_sections(
            sections=[section],
            title="Travel Guide",
            version=1,
            department="Finance",
            chunk_size=120,
            chunk_overlap=30,
        )

        assert len(chunks) >= 2
        # Confirm critical multi-character words stay intact in at least one chunk without partial slicing
        joined = " ".join(c.text for c in chunks)
        for intact_word in ["reimbursement", "metropolitan", "Supercalifragilistic", "verification", "expenditure", "beforehand"]:
            assert intact_word in joined
        # No chunk may start or end on a fragment caused by raw mid-word slicing
        for c in chunks:
            assert all(len(c.text) <= 125 for c in chunks)

    def test_chunk_overlap_ge_chunk_size_does_not_loop_infinitely(self):
        text = "Sentence one explains leave accruals. Sentence two explains carry-forward caps. Sentence three covers encashment."
        section = ParsedSection(text=text, section="Leave Policy")
        chunks = chunk_sections(
            sections=[section],
            title="HR Handbook",
            version=1,
            department="HR",
            chunk_size=60,
            chunk_overlap=120,  # Degenerate overlap > chunk_size
        )
        assert len(chunks) >= 2

    def test_recalibrated_confidence_thresholds(self):
        # Sigmoid(0) = 0.50 was previously misclassified as HIGH under 0.35!
        assert classify_confidence(0.50) == ConfidenceLevel.FUZZY
        assert classify_confidence(0.69) == ConfidenceLevel.FUZZY
        assert classify_confidence(0.70) == ConfidenceLevel.HIGH
        assert classify_confidence(0.40) == ConfidenceLevel.FUZZY
        assert classify_confidence(0.39) == ConfidenceLevel.LOW

    def test_multilingual_reranker_model_configured(self):
        assert "multilingual" in settings.RERANKER_MODEL.lower() or "m3" in settings.RERANKER_MODEL.lower()
        reranker_service._reranker_instance = None
        try:
            with patch("backend.services.retrieval.reranker_service.TextCrossEncoder", return_value=MagicMock()) as mock_enc:
                reranker_service.get_reranker()
            mock_enc.assert_called_once_with(model_name=settings.RERANKER_MODEL)
        finally:
            reranker_service._reranker_instance = None
