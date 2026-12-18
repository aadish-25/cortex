import logging
from typing import List, Optional
import uuid

from qdrant_client import QdrantClient, models

from backend.core.config import settings
from backend.models.enums import ClearanceLevel
from backend.db.qdrant import init_qdrant_collection
from backend.services.ingestion.chunking_service import DocumentChunk
from backend.services.retrieval.semantic_cache import invalidate_query_cache
from backend.services.vector.embedding_service import (
    generate_dense_embeddings,
    generate_sparse_embeddings,
    generate_sparse_query_embeddings,
)

logger = logging.getLogger(__name__)


def index_document_chunks(
    client: QdrantClient,
    document_id: uuid.UUID,
    version: int,
    department: str,
    clearance_level: ClearanceLevel,
    chunks: List[DocumentChunk],
    is_live: bool = False,
    collection_name: Optional[str] = None,
) -> int:
    """
    Embeds and stores document chunks in Qdrant (Decisions D4 & D6).
    - Uses stamped_content (D6 Identity Header) for vector math.
    - Staged version flip: default is_live=False keeps chunks invisible until activated (D4).
    Returns total points indexed.
    """
    if not chunks:
        return 0

    target_collection = collection_name or settings.QDRANT_COLLECTION
    init_qdrant_collection(client, collection_name=target_collection)

    # 1. Embed using the Decision D6 stamped content (anchors title, version, dept)
    stamped_texts = [c.stamped_content for c in chunks]
    dense_vectors = generate_dense_embeddings(stamped_texts)
    sparse_vectors = generate_sparse_embeddings(stamped_texts)

    # 2. Build Qdrant PointStruct records
    points: List[models.PointStruct] = []
    for idx, chunk in enumerate(chunks):
        point_id = str(uuid.uuid4())
        payload = {
            "document_id": str(document_id),
            # Canonical aliases used by evidence lookup and reconciliation.
            "doc_id": str(document_id),
            "chunk_index": idx,
            "version": version,
            "department": department,
            "clearance_level": clearance_level.value,
            "section": chunk.section,
            "page_number": chunk.page_number,
            "citation": chunk.citation,
            "text": chunk.text,
            "stamped_content": chunk.stamped_content,
            "is_live": is_live,  # Staged version flip: False until Qdrant confirms full index
        }

        points.append(
            models.PointStruct(
                id=point_id,
                vector={
                    "dense": dense_vectors[idx],
                    "bm25": sparse_vectors[idx],
                },
                payload=payload,
            )
        )

    # 3. Batch upsert into Qdrant
    client.upsert(
        collection_name=target_collection,
        points=points,
    )
    if is_live:
        invalidate_query_cache(client)
    logger.info(
        "Indexed %d chunks for document %s (v%d, is_live=%s)",
        len(points),
        document_id,
        version,
        is_live,
    )
    return len(points)


def purge_superseded_versions(
    client: QdrantClient,
    superseded_ids: List[uuid.UUID],
    collection_name: Optional[str] = None,
) -> int:
    """
    Purges Qdrant vectors belonging to superseded document version UUIDs.
    Because each uploaded document revision receives its own document_id UUID,
    deactivating older versions requires matching against all superseded IDs.
    """
    if not superseded_ids:
        return 0

    target_collection = collection_name or settings.QDRANT_COLLECTION
    id_strings = [str(uid) for uid in superseded_ids]
    client.delete(
        collection_name=target_collection,
        points_selector=models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="document_id",
                        match=models.MatchAny(any=id_strings),
                    )
                ]
            )
        ),
    )
    invalidate_query_cache(client, removed_document_ids=id_strings)
    logger.info("Purged superseded Qdrant vectors for %d document version(s).", len(id_strings))
    return len(id_strings)


def activate_document_version(
    client: QdrantClient,
    document_id: uuid.UUID,
    active_version: int,
    superseded_ids: Optional[List[uuid.UUID]] = None,
    collection_name: Optional[str] = None,
) -> None:
    """
    Ordered version flip switchover (Decision D4):
    1. Sets is_live = True for all chunks of active_version (avoids zero-live gap).
    2. Purges older version chunks sharing this document_id and any superseded_ids.

    Residual behavior: Because Qdrant does not provide multi-RPC transactions across
    separate Filter updates/deletes, a brief two-live window can exist between Step 1
    and Step 2 (or longer if Step 2 fails). Retrieval-side `deduplicate_hits_by_highest_version`
    in `reciprocal_rank_fusion` neutralizes stale-version leakage during that window.
    """
    target_collection = collection_name or settings.QDRANT_COLLECTION
    doc_id_str = str(document_id)

    # Step 1: Flip active version chunks to is_live = True
    client.set_payload(
        collection_name=target_collection,
        payload={"is_live": True},
        points=models.Filter(
            must=[
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchValue(value=doc_id_str),
                ),
                models.FieldCondition(
                    key="version",
                    match=models.MatchValue(value=active_version),
                ),
            ]
        ),
    )

    # Step 2: Delete any older-version chunks sharing this document_id
    client.delete(
        collection_name=target_collection,
        points_selector=models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="document_id",
                        match=models.MatchValue(value=doc_id_str),
                    ),
                ],
                must_not=[
                    models.FieldCondition(
                        key="version",
                        match=models.MatchValue(value=active_version),
                    ),
                ],
            )
        ),
    )

    # A new live version may answer cached questions better than the old chunks did.
    invalidate_query_cache(client)

    # Step 3: Purge chunks belonging to prior document revisions (distinct UUIDs)
    if superseded_ids:
        purge_superseded_versions(client, superseded_ids, collection_name=target_collection)

    logger.info(
        "Activated document %s v%d: is_live flipped to True, older versions purged.",
        document_id,
        active_version,
    )
