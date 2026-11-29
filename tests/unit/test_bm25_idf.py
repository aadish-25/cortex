"""
Regression tests for Issue 5: BM25 sparse vectors require Qdrant Modifier.IDF
and FastEmbed query_embed() on search queries.

Tests must fail on pre-fix code and pass after Fix 5.
"""
import uuid
from unittest.mock import MagicMock, patch

import pytest
from qdrant_client import QdrantClient, models

from backend.core.config import settings
from backend.db.qdrant import init_qdrant_collection
from backend.models.enums import ClearanceLevel
from backend.services.ingestion.chunking_service import DocumentChunk, stamp_identity_header
from backend.services.retrieval.retrieval_service import execute_hybrid_search
from backend.services.vector import embedding_service
from backend.services.vector.vector_service import index_document_chunks


def test_init_qdrant_collection_configures_bm25_idf_modifier():
    """Sparse bm25 index must explicitly configure models.Modifier.IDF."""
    qc = QdrantClient(":memory:")
    init_qdrant_collection(qc, collection_name="test_idf_cfg")
    info = qc.get_collection("test_idf_cfg")
    bm25_cfg = info.config.params.sparse_vectors["bm25"]
    assert bm25_cfg.modifier == models.Modifier.IDF


def test_sparse_query_embeddings_uses_query_embed_unit_weights():
    """Query sparse vectors must come from FastEmbed query_embed() with unit 1.0 weights."""
    assert hasattr(embedding_service, "generate_sparse_query_embeddings")
    vecs = embedding_service.generate_sparse_query_embeddings(["company travel policy x79z"])
    assert len(vecs) == 1
    assert len(vecs[0].indices) > 0
    assert all(float(v) == pytest.approx(1.0) for v in vecs[0].values)


@pytest.mark.asyncio
async def test_execute_hybrid_search_uses_query_sparse_embedding():
    """execute_hybrid_search must embed search queries via generate_sparse_query_embeddings."""
    mock_client = MagicMock()
    mock_client.query_points.return_value = MagicMock(points=[])

    with patch("backend.services.retrieval.retrieval_service.generate_dense_embeddings", return_value=[[0.1] * 384]), \
         patch("backend.services.retrieval.retrieval_service.generate_sparse_query_embeddings", return_value=[models.SparseVector(indices=[1], values=[1.0])]) as mock_q_sparse, \
         patch("backend.services.retrieval.retrieval_service.generate_sparse_embeddings", side_effect=AssertionError("Must not call doc embed on search query")):
        await execute_hybrid_search(
            client=mock_client,
            query="rare token policy",
            rbac_filter=models.Filter(),
        )
    mock_q_sparse.assert_called_once_with(["rare token policy"])


def test_bm25_idf_amplifies_rare_keyword_separation():
    """With Modifier.IDF + query_embed, a rare token dominates common filler words (>= 3x ratio)."""
    qc = QdrantClient(":memory:")
    coll = "test_idf_sep"
    init_qdrant_collection(qc, collection_name=coll)

    texts = [
        "company policy handbook overview",
        "company policy leave guidelines",
        "company policy special clause x79z",
    ]
    for idx, text in enumerate(texts):
        doc_id = uuid.uuid4()
        chunk = DocumentChunk(
            text=text,
            section="General",
            page_number=None,
            citation=f"[Doc {idx + 1}]",
            stamped_content=stamp_identity_header(f"Doc {idx + 1}", 1, "HR", "General", text),
        )
        with patch("backend.services.vector.vector_service.generate_dense_embeddings", return_value=[[0.1] * 384]):
            index_document_chunks(
                client=qc,
                document_id=doc_id,
                version=1,
                department="HR",
                clearance_level=ClearanceLevel.INTERNAL,
                chunks=[chunk],
                is_live=True,
                collection_name=coll,
            )

    q_vec = embedding_service.generate_sparse_query_embeddings(["company policy x79z"])[0]
    hits = qc.query_points(collection_name=coll, query=q_vec, using="bm25", limit=3).points
    assert len(hits) == 3
    assert "x79z" in hits[0].payload["text"]
    ratio = hits[0].score / max(1e-6, hits[1].score)
    assert ratio >= 3.0, f"Expected IDF rare-term score separation >= 3.0x, got {ratio:.2f}x ({hits[0].score:.4f} vs {hits[1].score:.4f})"
