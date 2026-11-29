"""
Unit tests for Weighted RRF and non-synthetic Optuna calibration pipeline (Task 11).
"""
from unittest.mock import MagicMock, patch

import pytest

from backend.services.retrieval.reranker_service import ScoredChunk
from backend.services.retrieval.retrieval_service import reciprocal_rank_fusion


def _hit(point_id: str, title: str = "Doc"):
    h = MagicMock()
    h.id = point_id
    h.payload = {"title": title, "text": f"text for {point_id}"}
    return h


class TestWeightedRRFAndCalibration:
    """Verifies parameterized alpha weighting in RRF and live Qdrant Optuna pipeline."""

    def test_alpha_weights_dense_vs_sparse_rankings(self):
        dense = [_hit("dense_1"), _hit("shared")]
        sparse = [_hit("sparse_1"), _hit("shared")]

        # Heavy dense weight (alpha=0.85): dense_1 rank0 beats sparse_1 rank0
        res_dense = reciprocal_rank_fusion(dense, sparse, k=60, top_k=3, alpha=0.85)
        assert [r["id"] for r in res_dense].index("dense_1") < [r["id"] for r in res_dense].index("sparse_1")

        # Heavy sparse weight (alpha=0.15): sparse_1 rank0 beats dense_1 rank0
        res_sparse = reciprocal_rank_fusion(dense, sparse, k=60, top_k=3, alpha=0.15)
        assert [r["id"] for r in res_sparse].index("sparse_1") < [r["id"] for r in res_sparse].index("dense_1")

    def test_extreme_alpha_selects_single_modality(self):
        dense = [_hit("d1"), _hit("d2")]
        sparse = [_hit("s1"), _hit("s2")]

        only_dense = reciprocal_rank_fusion(dense, sparse, k=60, top_k=5, alpha=1.0)
        assert {r["id"] for r in only_dense} == {"d1", "d2"}

        only_sparse = reciprocal_rank_fusion(dense, sparse, k=60, top_k=5, alpha=0.0)
        assert {r["id"] for r in only_sparse} == {"s1", "s2"}

    def test_tune_script_has_no_synthetic_simulation(self):
        import scripts.evals.tune_retrieval_params as tuner

        assert not hasattr(tuner, "simulate_retrieval_score")
        assert hasattr(tuner, "precompute_qdrant_candidates")

    def test_evaluate_benchmark_uses_real_rrf_and_reranker(self):
        import scripts.evals.tune_retrieval_params as tuner

        item = tuner.BENCHMARK_SUITE[0]
        dense = [_hit("p1"), _hit("p2")]
        sparse = [_hit("p2"), _hit("p3")]
        precomputed = [(item, dense, sparse)]

        high_chunk = ScoredChunk(
            chunk_id="p1",
            text="**Daily Meal Allowance:** **₹2,500 per day** and hotel up to ₹6,500 in Bengaluru.",
            citation="[Engineering Department Travel and Technical Offsite Policy]",
            section="Allowances",
            department="Engineering",
            clearance_level="Internal",
            score=0.85,
            payload={},
        )

        with patch("scripts.evals.tune_retrieval_params.rerank_chunks", return_value=[high_chunk]) as mock_rerank:
            res = tuner.evaluate_benchmark(alpha=0.6, top_k=2, tau=0.70, precomputed=precomputed)

        mock_rerank.assert_called_once()
        assert res["hit_at_k"] == 1.0
        assert res["mrr_at_k"] == 1.0
        assert res["f1_score"] > 0.0
