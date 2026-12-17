"""Semantic retrieval cache: standalone query embedding -> chunk ids.

Stores where the evidence was, never an answer. An entry is only visible to
users in the same access group (admin, or department + clearance), and on a
hit the chunks are fetched again through the user's RBAC filter and re-ranked
against the new query, so a cached id can never show a user more than a fresh
search would. Superseded or deleted chunks simply don't come back, and any
document change clears the whole collection, so new documents are never
hidden behind an old entry.
"""
from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass
from typing import List, Optional

from qdrant_client import QdrantClient, models

from backend.core.config import settings
from backend.models.enums import Role
from backend.models.user import User

logger = logging.getLogger(__name__)

_NAMESPACE = uuid.UUID("6f1c2a52-7d0e-4c55-9a43-3b1f0f6c8e21")


@dataclass
class CacheLookup:
    chunk_ids: List[str]
    similarity: Optional[float]
    vector: Optional[List[float]]  # reused by store() on a miss


def access_group(user: User) -> str:
    """Users who see exactly the same documents share cache entries."""
    if user.role == Role.ADMIN:
        return "admin"
    clearance = getattr(user.clearance_level, "value", user.clearance_level)
    return f"{user.department}|{clearance}"


def _normalize(query: str) -> str:
    return " ".join(query.lower().split())


def init_query_cache_collection(client: QdrantClient) -> None:
    name = settings.QDRANT_QUERY_CACHE_COLLECTION
    if not client.collection_exists(name):
        client.create_collection(
            collection_name=name,
            vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE),
        )
        logger.info("Created Qdrant query cache collection: %s", name)
    for field_name, schema in (("access_group", models.PayloadSchemaType.KEYWORD),
                               ("created_at", models.PayloadSchemaType.FLOAT)):
        try:
            client.create_payload_index(collection_name=name, field_name=field_name, field_schema=schema)
        except Exception:
            pass


def _embed(query: str) -> List[float]:
    from backend.services.vector.embedding_service import generate_dense_embeddings

    return generate_dense_embeddings([_normalize(query)])[0]


def lookup(client: QdrantClient, user: User, query: str) -> CacheLookup:
    """Nearest cached query for this access group within the TTL, if similar enough."""
    vector = _embed(query)
    name = settings.QDRANT_QUERY_CACHE_COLLECTION
    if not client.collection_exists(name):
        return CacheLookup([], None, vector)
    fresh_after = time.time() - settings.SEMANTIC_CACHE_TTL_HOURS * 3600
    points = client.query_points(
        collection_name=name,
        query=vector,
        query_filter=models.Filter(must=[
            models.FieldCondition(key="access_group", match=models.MatchValue(value=access_group(user))),
            models.FieldCondition(key="created_at", range=models.Range(gte=fresh_after)),
        ]),
        limit=1,
        with_payload=True,
    ).points
    if not points:
        return CacheLookup([], None, vector)
    best = points[0]
    if best.score < settings.SEMANTIC_CACHE_THRESHOLD:
        return CacheLookup([], float(best.score), vector)
    ids = [str(i) for i in (best.payload or {}).get("chunk_ids", [])]
    return CacheLookup(ids, float(best.score), vector)


def store(client: QdrantClient, user: User, query: str, chunk_ids: List[str],
          vector: Optional[List[float]] = None) -> None:
    """Remember which chunks answered this query. The same query overwrites its entry."""
    ids = [str(i) for i in chunk_ids if i]
    if not ids:
        return
    init_query_cache_collection(client)
    group = access_group(user)
    client.upsert(
        collection_name=settings.QDRANT_QUERY_CACHE_COLLECTION,
        points=[models.PointStruct(
            id=str(uuid.uuid5(_NAMESPACE, f"{group}\n{_normalize(query)}")),
            vector=vector or _embed(query),
            payload={"access_group": group, "query": query[:500], "chunk_ids": ids, "created_at": time.time()},
        )],
    )


def invalidate_query_cache(client: QdrantClient) -> None:
    """Clear every entry. Called whenever document chunks are added, flipped live or removed."""
    name = settings.QDRANT_QUERY_CACHE_COLLECTION
    try:
        if client.collection_exists(name):
            # Dropping the collection is the one call that surely removes everything;
            # the next store() recreates it.
            client.delete_collection(name)
    except Exception as exc:
        logger.warning("Query cache invalidation failed: %s", exc)
