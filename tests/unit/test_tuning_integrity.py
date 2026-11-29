"""
Regression tests for Issue 7: Optuna tuning script must use gold chunk IDs/spans,
enforce 3D RBAC filtering + query_embed, and strictly separate DEV tuning from TEST scoring.

Tests must fail before Fix 7 and pass after Fix 7.
"""
from unittest.mock import MagicMock, patch

from qdrant_client import models

import scripts.evals.tune_retrieval_params as tuner
from backend.services.retrieval.reranker_service import ScoredChunk


def test_benchmark_suite_has_disjoint_dev_and_test_splits_with_gold_spans():
    assert hasattr(tuner, "get_split_items")
    dev_items = tuner.get_split_items("dev")
    test_items = tuner.get_split_items("test")
    assert len(dev_items) >= 4
    assert len(test_items) >= 4
    assert {i.query for i in dev_items}.isdisjoint({i.query for i in test_items})
    assert all(getattr(i, "gold_chunk_spans", None) or getattr(i, "gold_chunk_ids", None) for i in tuner.BENCHMARK_SUITE)


def test_gold_matcher_rejects_title_only_and_requires_gold_id_or_span():
    assert hasattr(tuner, "_chunk_is_gold")
    item = tuner.BENCHMARK_SUITE[0]
    wrong_chunk_from_same_doc = "Vande Bharat rail bookings require VP signoff; ₹2,500 is unrelated here."
    # Title matches citation AND even contains a stray keyword, yet misses the actual gold span/id:
    assert tuner._chunk_is_gold(
        chunk_id="wrong-id",
        chunk_text="Vande Bharat rail travel guidelines apply to all domestic offsite hotel bookings.",
        citation=f"[{item.expected_doc_title}, Section: Rail]",
        item=item,
    ) is False

    gold_span = item.gold_chunk_spans[0]
    assert tuner._chunk_is_gold(
        chunk_id="cand-1",
        chunk_text=f"Policy details: {gold_span} in Bengaluru.",
        citation=f"[{item.expected_doc_title}]",
        item=item,
    ) is True


def test_precompute_applies_3d_rbac_filter_and_query_embed():
    mock_client = MagicMock()
    mock_client.get_collection.return_value = MagicMock(points_count=10)
    mock_client.scroll.return_value = ([], None)
    mock_client.query_points.return_value = MagicMock(points=[])

    item = tuner.BENCHMARK_SUITE[0]
    with patch("scripts.evals.tune_retrieval_params.generate_dense_embeddings", return_value=[[0.1] * 384]), \
         patch("scripts.evals.tune_retrieval_params.generate_sparse_query_embeddings", return_value=[models.SparseVector(indices=[1], values=[1.0])]) as mock_q_sparse:
        tuner.precompute_qdrant_candidates(mock_client, items=[item])

    mock_q_sparse.assert_called_once()
    q_filter = mock_client.query_points.call_args_list[0].kwargs["query_filter"]
    must_keys = {cond.key for cond in q_filter.must}
    assert {"is_live", "clearance_level"}.issubset(must_keys), f"RBAC clearance missing in filter: {must_keys}"
    should_keys = {cond.key for cond in (q_filter.should or [])}
    assert "department" in should_keys, f"RBAC department missing in filter: {should_keys}"


def test_optuna_calibration_tunes_on_dev_and_reports_heldout_test():
    mock_client = MagicMock()
    mock_client.get_collection.return_value = MagicMock(points_count=50)
    mock_client.scroll.return_value = ([], None)

    def _fake_query(*args, **kwargs):
        pt = MagicMock()
        pt.id = "gold-pt"
        pt.payload = {"document_id": "d1", "version": 1, "text": tuner.BENCHMARK_SUITE[0].gold_chunk_spans[0], "citation": "[Travel]"}
        return MagicMock(points=[pt])

    mock_client.query_points.side_effect = _fake_query
    seen_split_lengths = []
    orig_eval = tuner.evaluate_benchmark

    def _spy_eval(*args, **kwargs):
        pre = kwargs.get("precomputed")
        seen_split_lengths.append([pair[0].split for pair in pre])
        return orig_eval(*args, **kwargs)

    def _fake_rerank(query, candidates, top_k=5):
        c = candidates[0]
        return [
            ScoredChunk(
                chunk_id=c["id"],
                text=c["text"],
                citation=c.get("citation", ""),
                section="",
                department="Engineering",
                clearance_level="Internal",
                score=0.90,
                payload=c,
            )
        ]

    with patch("scripts.evals.tune_retrieval_params.generate_dense_embeddings", side_effect=lambda qs: [[0.1] * 384] * len(qs)), \
         patch("scripts.evals.tune_retrieval_params.generate_sparse_query_embeddings", side_effect=lambda qs: [models.SparseVector(indices=[1], values=[1.0])] * len(qs)), \
         patch("scripts.evals.tune_retrieval_params.rerank_chunks", side_effect=_fake_rerank), \
         patch("scripts.evals.tune_retrieval_params.evaluate_benchmark", side_effect=_spy_eval):
        result = tuner.run_optuna_calibration(n_trials=2, qdrant_client=mock_client)

    # First 2 calls are Optuna DEV trials (only 'dev' items); final call evaluates 'test' items once
    assert all(all(s == "dev" for s in batch) for batch in seen_split_lengths[:-1])
    assert all(s == "test" for s in seen_split_lengths[-1])
    assert "dev_best_metrics" in result
    assert "test_holdout_metrics" in result
