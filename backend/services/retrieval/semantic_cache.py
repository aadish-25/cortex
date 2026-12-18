"""Retrieval cache: the user's question (+ access group + document scope) -> chunk ids.

Stores where the evidence was, never an answer. An entry is only visible to
users in the same access group (admin, or department + clearance), and on a
hit the chunks are fetched again through the user's RBAC filter (live versions only)
and re-ranked against the new query; only a HIGH result is served. So a cached id
can never show a user more than a fresh search would, and an irrelevant hit is
dropped. The key is the user's own words, never the router's rewrite (which
differs run to run), plus the conversation's document scope, so "rotation" asked
in a Northstar conversation and asked cold are different entries. Follow-ups that
lean on history are not cached at all (the orchestrator decides). New or changed
documents clear everything; removed documents clear only entries that used them.
"""
from __future__ import annotations

import logging
import re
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
    exact: bool = False


def access_group(user: User) -> str:
    """Users who see exactly the same documents share cache entries."""
    if user.role == Role.ADMIN:
        return "admin"
    clearance = getattr(user.clearance_level, "value", user.clearance_level)
    return f"{user.department}|{clearance}"


def _normalize(query: str) -> str:
    """Case, spacing and punctuation do not make a different question."""
    return " ".join(re.sub(r"[^\w%.]+", " ", query.lower()).split()).strip(" .")


def _entry_id(group: str, scope_key: str, query: str) -> str:
    return str(uuid.uuid5(_NAMESPACE, f"{group}\n{scope_key}\n{_normalize(query)}"))


def init_query_cache_collection(client: QdrantClient) -> None:
    name = settings.QDRANT_QUERY_CACHE_COLLECTION
    if not client.collection_exists(name):
        client.create_collection(
            collection_name=name,
            vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE),
        )
        logger.info("Created Qdrant query cache collection: %s", name)
    for field_name, schema in (("access_group", models.PayloadSchemaType.KEYWORD),
                               ("scope", models.PayloadSchemaType.KEYWORD),
                               ("doc_ids", models.PayloadSchemaType.KEYWORD),
                               ("created_at", models.PayloadSchemaType.FLOAT)):
        try:
            client.create_payload_index(collection_name=name, field_name=field_name, field_schema=schema)
        except Exception:
            pass


def _embed(query: str) -> List[float]:
    from backend.services.vector.embedding_service import generate_dense_embeddings

    return generate_dense_embeddings([_normalize(query)])[0]


def lookup(client: QdrantClient, user: User, query: str, scope_key: str = "") -> CacheLookup:
    """The cached chunk ids for this question, within the TTL.

    `query` is the user's own message (not the router's rewrite). First an exact match on the
    normalized text; then the nearest earlier question from the same access group and the same
    document scope, if similar enough.
    """
    name = settings.QDRANT_QUERY_CACHE_COLLECTION
    group = access_group(user)
    fresh_after = time.time() - settings.SEMANTIC_CACHE_TTL_HOURS * 3600
    if not client.collection_exists(name):
        return CacheLookup([], None, _embed(query))
    exact = client.retrieve(collection_name=name, ids=[_entry_id(group, scope_key, query)], with_payload=True)
    if exact:
        payload = exact[0].payload or {}
        if float(payload.get("created_at") or 0) >= fresh_after:
            return CacheLookup([str(i) for i in payload.get("chunk_ids", [])], 1.0, None, exact=True)
    vector = _embed(query)
    points = client.query_points(
        collection_name=name,
        query=vector,
        query_filter=models.Filter(must=[
            models.FieldCondition(key="access_group", match=models.MatchValue(value=group)),
            models.FieldCondition(key="scope", match=models.MatchValue(value=scope_key)),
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


def store(client: QdrantClient, user: User, query: str, scope_key: str, chunk_ids: List[str],
          doc_ids: List[str], vector: Optional[List[float]] = None) -> None:
    """Remember which chunks answered this question. The same question overwrites its entry."""
    ids = [str(i) for i in chunk_ids if i]
    if not ids:
        return
    init_query_cache_collection(client)
    group = access_group(user)
    client.upsert(
        collection_name=settings.QDRANT_QUERY_CACHE_COLLECTION,
        points=[models.PointStruct(
            id=_entry_id(group, scope_key, query),
            vector=vector or _embed(query),
            payload={"access_group": group, "scope": scope_key, "query": query[:500], "chunk_ids": ids,
                     "doc_ids": [str(d) for d in doc_ids], "created_at": time.time()},
        )],
    )


def invalidate_query_cache(client: QdrantClient, removed_document_ids: Optional[List[str]] = None) -> None:
    """Forget cached searches a document change can affect.

    - Chunks removed (a document deleted, an old version purged): only entries that used one of
      those documents. Other entries never pointed at them, and a re-fetch would drop them anyway.
    - Chunks added or flipped live (removed_document_ids=None): everything, because new text may
      answer any earlier question better than what was cached.
    The document-name catalogue (doc_scope) is rebuilt in both cases.
    """
    from backend.services.retrieval.doc_scope import invalidate_catalogue

    invalidate_catalogue()
    name = settings.QDRANT_QUERY_CACHE_COLLECTION
    try:
        if not client.collection_exists(name):
            return
        if removed_document_ids:
            client.delete(
                collection_name=name,
                points_selector=models.FilterSelector(filter=models.Filter(must=[
                    models.FieldCondition(key="doc_ids", match=models.MatchAny(any=[str(d) for d in removed_document_ids])),
                ])),
            )
        else:
            # Dropping the collection is the one call that surely removes everything;
            # the next store() recreates it.
            client.delete_collection(name)
    except Exception as exc:
        logger.warning("Query cache invalidation failed: %s", exc)
