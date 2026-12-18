"""
Bidirectional Reconciliation Sweeper — Phase 7 Background Workers (Decision D8)

Performs bidirectional consistency checks between PostgreSQL and Qdrant:
  1. Forward Pass (SQL -> Qdrant):
     Ensures every active document (is_live=True, status=ACTIVE) has indexed
     vectors in Qdrant. If missing, flags doc for reindex.
  2. Reverse Pass (Qdrant -> SQL):
     Identifies and purges orphan vectors in Qdrant whose parent document
     no longer exists or is no longer marked is_live=True.

Guarded by Redis Distributed Lock ('cortex:lock:reconcile_lock') with a 60s TTL
and an owner token for safe release (prevents a process from deleting another
worker's lock after TTL expiry).
"""

import asyncio
import logging
import uuid
from typing import Any, Dict, List, Optional, Set

from qdrant_client import QdrantClient, models
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from backend.core.config import settings
from backend.db.redis import get_redis_client
from backend.models.document import Document
from backend.models.enums import AuditCategory, DocumentStatus
from backend.models.memory import MemoryStatus, MemorySyncStatus, UserMemory
from backend.services.auth.audit_service import log_audit_event
from backend.services.memory.memory_store import memory_store

logger = logging.getLogger(__name__)

RECONCILE_LOCK_KEY = "cortex:lock:reconcile_lock"
RECONCILE_LOCK_TTL = 60  # seconds
SCROLL_BATCH_SIZE = 200  # Points per Qdrant scroll page

# Lua script: atomically release lock only if owner token matches
_RELEASE_LOCK_LUA = """
if redis.call('get', KEYS[1]) == ARGV[1] then
    return redis.call('del', KEYS[1])
else
    return 0
end
"""


async def _acquire_lock(redis, lock_key: str, ttl: int) -> Optional[str]:
    """
    Acquire a distributed Redis lock with an owner token.
    Returns the owner token string on success, None if lock is already held.
    """
    token = str(uuid.uuid4())
    acquired = await redis.set(lock_key, token, nx=True, ex=ttl)
    return token if acquired else None


async def _release_lock(redis, lock_key: str, owner_token: str) -> bool:
    """
    Atomically release a Redis lock only if our owner token still matches.
    Returns True if released, False if the lock had expired and was claimed by another worker.
    """
    try:
        result = await redis.eval(_RELEASE_LOCK_LUA, 1, lock_key, owner_token)
        return bool(result)
    except Exception as exc:
        logger.warning("Failed to release reconcile lock '%s': %s", lock_key, exc)
        return False


async def _scroll_all_points(
    qdrant_client: QdrantClient,
    collection_name: str,
    payload_keys: Optional[List[str]] = None,
    raise_on_error: bool = False,
) -> List[Any]:
    """
    Paginate through all points in a Qdrant collection using the scroll API.
    Fetches SCROLL_BATCH_SIZE points per page until exhausted. `payload_keys` limits the payload
    to the fields the caller reads (the chunk text is never needed here).
    """
    all_points: List[Any] = []
    offset = None

    while True:
        scroll_kwargs: Dict[str, Any] = {
            "collection_name": collection_name,
            "limit": SCROLL_BATCH_SIZE,
            "with_payload": payload_keys if payload_keys else True,
            "with_vectors": False,
        }
        if offset is not None:
            scroll_kwargs["offset"] = offset

        try:
            scroll_res = await asyncio.to_thread(qdrant_client.scroll, **scroll_kwargs)
        except Exception as exc:
            logger.warning("Qdrant scroll failed at offset=%s: %s", offset, exc)
            if raise_on_error:
                raise
            break

        points, next_offset = scroll_res if isinstance(scroll_res, tuple) else (scroll_res[0], scroll_res[1] if len(scroll_res) > 1 else None)
        all_points.extend(points)

        if not next_offset:
            break
        offset = next_offset

    return all_points


async def run_reconciliation_sweeper(
    session: AsyncSession,
    qdrant_client: QdrantClient,
) -> Dict[str, Any]:
    """
    Executes bidirectional reconciliation between PostgreSQL and Qdrant under a Redis lock.
    Fail-closed: if Redis is unavailable, skips the sweep to prevent concurrent corruption.
    """
    redis = get_redis_client()

    # Fail-closed: require Redis for distributed lock
    if redis is None:
        logger.warning("Reconciliation sweeper skipped: Redis unavailable (fail-closed mode).")
        return {"status": "SKIPPED", "reason": "Redis unavailable — fail-closed"}

    owner_token: Optional[str] = None
    try:
        owner_token = await _acquire_lock(redis, RECONCILE_LOCK_KEY, RECONCILE_LOCK_TTL)
        if owner_token is None:
            logger.info("Reconciliation sweeper skipped: lock '%s' is held by another worker.", RECONCILE_LOCK_KEY)
            return {"status": "SKIPPED", "reason": "Distributed lock already held"}
    except Exception as exc:
        logger.warning("Redis lock acquisition failed (aborting sweep — fail-closed): %s", exc)
        return {"status": "SKIPPED", "reason": f"Lock acquisition error: {exc}"}

    try:
        stats: Dict[str, Any] = {
            "status": "SUCCESS",
            "active_docs_scanned": 0,
            "missing_docs_flagged": 0,
            "orphan_points_purged": 0,
            "errors": [],
        }

        # One scroll of the document collection (id fields only) serves both passes. It used to
        # be one Qdrant count per active document plus a full-payload scroll.
        # If the scroll fails, both passes are skipped: an empty or partial point list would make
        # every document look like it has no vectors.
        try:
            all_points: Optional[List[Any]] = await _scroll_all_points(
                qdrant_client,
                settings.QDRANT_COLLECTION,
                payload_keys=["doc_id", "document_id"],
                raise_on_error=True,
            )
        except Exception as exc:
            all_points = None
            logger.warning("Sweeper: document collection scroll failed; skipping both passes: %s", exc)
            stats["errors"].append(f"Document scroll failed: {exc}")

        def _point_doc_id(point: Any) -> Optional[str]:
            payload = point.payload or {}
            doc_id = payload.get("doc_id") or payload.get("document_id")
            return str(doc_id) if doc_id else None

        # -------------------------------------------------------------------
        # 1. Forward Pass: Active SQL Documents -> Qdrant Vector Existence
        # -------------------------------------------------------------------
        stmt = select(Document).where(
            Document.is_live == True,  # noqa: E712
            Document.status == DocumentStatus.ACTIVE,
        )
        res = await session.execute(stmt)
        active_docs = list(res.scalars().all())
        stats["active_docs_scanned"] = len(active_docs)

        if all_points is not None:
            docs_with_vectors: Set[str] = {d for d in (_point_doc_id(p) for p in all_points) if d}
            for doc in active_docs:
                if str(doc.id) not in docs_with_vectors:
                    logger.warning("Sweeper: Active document_id=%s has no vectors in Qdrant; flagging for reindex.", doc.id)
                    doc.status = DocumentStatus.UPDATING
                    doc.is_live = False
                    session.add(doc)
                    stats["missing_docs_flagged"] += 1

        if stats["missing_docs_flagged"] > 0:
            await session.commit()

        # -------------------------------------------------------------------
        # 2. Reverse Pass: Qdrant Vectors -> Live SQL Document Existence
        #    Keep live vectors belonging to zero-downtime UPDATING docs protected.
        # -------------------------------------------------------------------
        if all_points is not None:
            try:
                live_stmt = select(Document.id).where(Document.is_live == True)  # noqa: E712
                live_res = await session.execute(live_stmt)
                live_doc_ids: Set[str] = {str(did) for did in live_res.scalars().all()}

                orphan_ids: List[str] = []
                for point in all_points:
                    doc_id = _point_doc_id(point)
                    if doc_id and doc_id not in live_doc_ids:
                        orphan_ids.append(str(point.id))

                if orphan_ids:
                    await asyncio.to_thread(
                        qdrant_client.delete,
                        collection_name=settings.QDRANT_COLLECTION,
                        points_selector=models.PointIdsList(points=orphan_ids),
                    )
                    stats["orphan_points_purged"] = len(orphan_ids)
                    logger.info("Sweeper: Purged %d orphan Qdrant points.", len(orphan_ids))
            except Exception as exc:
                logger.warning("Reverse sweep failed: %s", exc)
                stats["errors"].append(f"Reverse sweep failed: {exc}")

        # -------------------------------------------------------------------
        # 3. User Memory Reconciliation (PostgreSQL user_memories <-> Qdrant)
        # -------------------------------------------------------------------
        mem_stats = await reconcile_user_memories(session, qdrant_client)
        stats["memories_upserted"] = mem_stats["upserted"]
        stats["memories_deleted"] = mem_stats["deleted"]
        stats["memory_orphans_purged"] = mem_stats["orphans_purged"]
        stats["errors"].extend(mem_stats["errors"])

        # Audit log the sweeper run
        await log_audit_event(
            session=session,
            event_tag="SWEEPER_RECONCILIATION_COMPLETED",
            category=AuditCategory.ADMIN,
            status_code=200,
            details=(
                f"Sweeper finished: scanned={stats['active_docs_scanned']}, "
                f"flagged={stats['missing_docs_flagged']}, purged={stats['orphan_points_purged']}, "
                f"mem_upserted={stats['memories_upserted']}, mem_deleted={stats['memories_deleted']}, "
                f"mem_orphans={stats['memory_orphans_purged']}"
            ),
        )

        return stats

    finally:
        # Safe release: only deletes the lock if our token still matches
        if owner_token and redis is not None:
            released = await _release_lock(redis, RECONCILE_LOCK_KEY, owner_token)
            if not released:
                logger.warning(
                    "Sweeper lock '%s' could not be released (may have expired and been acquired by another worker).",
                    RECONCILE_LOCK_KEY,
                )


async def reconcile_user_memories(
    session: AsyncSession,
    qdrant_client: QdrantClient,
) -> Dict[str, Any]:
    """
    Reconciles PostgreSQL `user_memories` with Qdrant `cortex_user_memories`:
      1. Retries rows with `sync_status = pending_upsert`.
      2. Retries rows with `sync_status = pending_delete`.
      3. Purges orphan vectors in Qdrant whose ID is not an active PostgreSQL memory.
         Uses paginated scroll to handle large memory collections.
    """
    mem_stats: Dict[str, Any] = {
        "upserted": 0,
        "deleted": 0,
        "orphans_purged": 0,
        "errors": [],
    }
    try:
        # 1. Retry pending upserts
        upsert_stmt = select(UserMemory).where(
            UserMemory.sync_status == MemorySyncStatus.PENDING_UPSERT.value,
            UserMemory.status == MemoryStatus.ACTIVE.value,
        )
        pending_upserts = list((await session.execute(upsert_stmt)).scalars().all())
        for mem in pending_upserts:
            if await memory_store.upsert_point(qdrant_client, mem):
                mem.sync_status = MemorySyncStatus.SYNCED.value
                session.add(mem)
                mem_stats["upserted"] += 1

        # 2. Retry pending deletes (for deleted or superseded rows)
        delete_stmt = select(UserMemory).where(
            UserMemory.sync_status == MemorySyncStatus.PENDING_DELETE.value,
        )
        pending_deletes = list((await session.execute(delete_stmt)).scalars().all())
        if pending_deletes:
            point_ids = [str(m.id) for m in pending_deletes]
            if await memory_store.delete_points(qdrant_client, point_ids):
                for mem in pending_deletes:
                    mem.sync_status = MemorySyncStatus.SYNCED.value
                    session.add(mem)
                mem_stats["deleted"] = len(pending_deletes)

        if mem_stats["upserted"] or mem_stats["deleted"]:
            await session.commit()

        # 3. Reverse pass: purge Qdrant points not active in PostgreSQL
        #    Paginated scroll to handle large memory collections.
        if qdrant_client.collection_exists(settings.QDRANT_USER_MEMORIES_COLLECTION):
            active_ids = {
                str(mid)
                for mid in (
                    await session.execute(
                        select(UserMemory.id).where(UserMemory.status == MemoryStatus.ACTIVE.value)
                    )
                ).scalars().all()
            }
            all_mem_points = await _scroll_all_points(
                qdrant_client, settings.QDRANT_USER_MEMORIES_COLLECTION, payload_keys=["user_id"]
            )
            orphan_ids = [
                str(p.id)
                for p in all_mem_points
                if (p.payload or {}).get("user_id") and str(p.id) not in active_ids
            ]
            if orphan_ids and await memory_store.delete_points(qdrant_client, orphan_ids):
                mem_stats["orphans_purged"] = len(orphan_ids)
    except Exception as exc:
        logger.warning("User memory reconciliation failed: %s", exc)
        mem_stats["errors"].append(f"Memory reconciliation failed: {exc}")

    return mem_stats
