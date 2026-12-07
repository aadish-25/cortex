import logging
import os
from typing import List, Optional

from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import models

from backend.core.config import settings

logger = logging.getLogger(__name__)

# Cap ONNX intra-op threads to physical-core range to avoid Windows SMT/CPU contention
_DEFAULT_ONNX_THREADS: int = max(2, min(8, (os.cpu_count() or 4) // 2))

# Singletons for FastEmbed models (prevents reloading ONNX weights on each call)
_dense_model: Optional[TextEmbedding] = None
_sparse_model: Optional[SparseTextEmbedding] = None


def get_dense_model() -> TextEmbedding:
    """Lazy-loads the FastEmbed dense embedding model (BAAI/bge-small-en-v1.5, 384d)."""
    global _dense_model
    if _dense_model is None:
        _dense_model = TextEmbedding(model_name=settings.EMBEDDING_MODEL, threads=_DEFAULT_ONNX_THREADS)
    return _dense_model


def get_sparse_model() -> SparseTextEmbedding:
    """Lazy-loads the FastEmbed BM25 sparse lexical model."""
    global _sparse_model
    if _sparse_model is None:
        _sparse_model = SparseTextEmbedding(model_name="Qdrant/bm25", threads=_DEFAULT_ONNX_THREADS)
    return _sparse_model


def generate_dense_embeddings(texts: List[str]) -> List[List[float]]:
    """
    Generates 384-dimensional dense vectors using FastEmbed BGE-small.
    Returns a list of float arrays, ready for Qdrant cosine similarity search.
    """
    if not texts:
        return []
    model = get_dense_model()
    embeddings = list(model.embed(texts))
    return [vec.tolist() for vec in embeddings]


def _to_qdrant_sparse_vectors(embeddings) -> List[models.SparseVector]:
    return [
        models.SparseVector(
            indices=vec.indices.tolist(),
            values=vec.values.tolist(),
        )
        for vec in embeddings
    ]


def generate_sparse_embeddings(texts: List[str]) -> List[models.SparseVector]:
    """
    Generates BM25 document sparse vectors using FastEmbed `model.embed` (document TF).
    Pairs with Qdrant's `Modifier.IDF` index on collection creation.
    """
    if not texts:
        return []
    model = get_sparse_model()
    return _to_qdrant_sparse_vectors(model.embed(texts))


def generate_sparse_query_embeddings(queries: List[str]) -> List[models.SparseVector]:
    """
    Generates BM25 query sparse vectors using FastEmbed `model.query_embed`
    (unit-weight stemmed query tokens matching Qdrant `Modifier.IDF`).
    """
    if not queries:
        return []
    model = get_sparse_model()
    return _to_qdrant_sparse_vectors(model.query_embed(queries))


def warmup_embedding_models() -> None:
    """Preloads and runs realistic warm queries on dense + sparse ONNX models at server boot."""
    generate_dense_embeddings(["corporate policy inquiry for department allowance and travel expenses"])
    generate_sparse_query_embeddings(["corporate policy inquiry for department allowance and travel expenses"])
