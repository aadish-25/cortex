"""
Regression tests for Issue 1: Zero-downtime staged document reindexing.

All tests must fail against pre-fix code (where trigger_document_reindex
quarantines live vectors to is_live=False and reindex_document_task deletes
live vectors before indexing replacements) and pass after Fix 1.
"""
import asyncio
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from qdrant_client import QdrantClient, models
from sqlmodel import select

from backend.core.config import settings
from backend.db.database import async_session
from backend.models.document import Document
from backend.models.enums import ClearanceLevel, DocumentStatus
from backend.services.admin.admin_service import trigger_document_reindex
from backend.services.ingestion.chunking_service import DocumentChunk
from backend.services.ingestion.document_service import mark_document_failed
from backend.services.ingestion.ingestion_service import ParsedSection
from backend.services.vector.vector_service import index_document_chunks
from backend.worker.sweeper import run_reconciliation_sweeper
from backend.worker.tasks import reindex_document_task


def _count_live_points(client: QdrantClient, doc_id: uuid.UUID, version: int | None = None) -> int:
    must = [
        models.FieldCondition(key="document_id", match=models.MatchValue(value=str(doc_id))),
        models.FieldCondition(key="is_live", match=models.MatchValue(value=True)),
    ]
    if version is not None:
        must.append(models.FieldCondition(key="version", match=models.MatchValue(value=version)))
    return client.count(
        collection_name=settings.QDRANT_COLLECTION,
        count_filter=models.Filter(must=must),
        exact=True,
    ).count


def _index_dummy_live_v1(client: QdrantClient, doc_id: uuid.UUID, version: int = 1) -> None:
    chunks = [
        DocumentChunk(
            text="Live v1 engineering travel policy allows Rs 2500 daily meals.",
            section="Meals",
            page_number=None,
            citation="[Travel Policy, Section: Meals]",
            stamped_content="[Document: Travel Policy | Version: 1 | Department: Engineering | Section: Meals]\n\nLive v1 engineering travel policy allows Rs 2500 daily meals.",
        )
    ]
    with patch("backend.services.vector.vector_service.generate_dense_embeddings", return_value=[[0.1] * 384]), \
         patch("backend.services.vector.vector_service.generate_sparse_embeddings", return_value=[models.SparseVector(indices=[1], values=[1.0])]):
        index_document_chunks(
            client=client,
            document_id=doc_id,
            version=version,
            department="Engineering",
            clearance_level=ClearanceLevel.INTERNAL,
            chunks=chunks,
            is_live=True,
        )


@pytest.mark.asyncio
async def test_trigger_reindex_preserves_live_doc_and_vectors(async_session_factory, tmp_path):
    """Queueing a reindex on a live doc must keep SQL is_live=True and Qdrant is_live=True."""
    qdrant = QdrantClient(":memory:")
    doc_id = uuid.uuid4()
    _index_dummy_live_v1(qdrant, doc_id, version=1)

    src = tmp_path / f"live_reindex_{doc_id.hex[:6]}.md"
    src.write_text("# Meals\nDaily meals Rs 2500.", encoding="utf-8")

    async with async_session_factory() as session:
        doc = Document(
            id=doc_id,
            filename=src.name,
            file_hash=f"hash_{uuid.uuid4().hex}",
            title="Live Reindex Doc",
            department="Engineering",
            clearance_level=ClearanceLevel.INTERNAL,
            status=DocumentStatus.ACTIVE,
            version=1,
            is_live=True,
            storage_path=str(src),
        )
        session.add(doc)
        await session.commit()

        try:
            with patch("backend.db.qdrant.get_qdrant_client", return_value=qdrant), \
                 patch("backend.worker.tasks.reindex_document_task.delay") as mock_delay:
                res = await trigger_document_reindex(session, doc_id)
                assert res["status"] == "REINDEX_QUEUED"
                mock_delay.assert_called_once_with(str(doc_id))

            refreshed = (await session.execute(select(Document).where(Document.id == doc_id))).scalars().first()
            assert refreshed is not None
            assert refreshed.status == DocumentStatus.UPDATING
            assert refreshed.is_live is True
            assert _count_live_points(qdrant, doc_id, version=1) == 1
        finally:
            row = (await session.execute(select(Document).where(Document.id == doc_id))).scalars().first()
            if row is not None:
                await session.delete(row)
                await session.commit()


def test_reindex_task_keeps_live_vectors_until_new_version_activates(tmp_path):
    """During reindex_document_task, v1 vectors stay is_live=True until replacement v2 finishes indexing."""
    qdrant = QdrantClient(":memory:")
    doc_id = uuid.uuid4()
    _index_dummy_live_v1(qdrant, doc_id, version=1)

    src = tmp_path / f"worker_reindex_{doc_id.hex[:6]}.md"
    src.write_text("# Meals\nUpdated daily meals Rs 3000.", encoding="utf-8")

    async def _seed():
        async with async_session() as session:
            doc = Document(
                id=doc_id,
                filename=src.name,
                file_hash=f"hash_{uuid.uuid4().hex}",
                title="Worker Reindex Doc",
                department="Engineering",
                clearance_level=ClearanceLevel.INTERNAL,
                status=DocumentStatus.UPDATING,
                version=1,
                is_live=True,
                storage_path=str(src),
            )
            session.add(doc)
            await session.commit()

    async def _cleanup():
        async with async_session() as session:
            row = (await session.execute(select(Document).where(Document.id == doc_id))).scalars().first()
            if row is not None:
                await session.delete(row)
                await session.commit()

    asyncio.run(_seed())
    live_counts_before_new_index: list[int] = []

    try:
        def _wrapped_index(*args, **kwargs):
            # Capture live Qdrant availability right before replacement indexing happens.
            live_counts_before_new_index.append(_count_live_points(qdrant, doc_id))
            with patch("backend.services.vector.vector_service.generate_dense_embeddings", return_value=[[0.2] * 384]), \
                 patch("backend.services.vector.vector_service.generate_sparse_embeddings", return_value=[models.SparseVector(indices=[2], values=[1.0])]):
                return index_document_chunks(*args, **kwargs)

        with patch("backend.db.qdrant.get_qdrant_client", return_value=qdrant), \
             patch("backend.services.vector.vector_service.index_document_chunks", side_effect=_wrapped_index), \
             patch("backend.services.ingestion.ingestion_service.parse_file", return_value=[ParsedSection(text="Updated daily meals Rs 3000.", section="Meals")]):
            res = reindex_document_task.run(str(doc_id))

        assert res["status"] == "COMPLETED"
        assert live_counts_before_new_index == [1], "Existing live vectors disappeared before replacement indexing finished"

        # Old v1 must now be deleted and replacement version must be live.
        all_points, _ = qdrant.scroll(
            collection_name=settings.QDRANT_COLLECTION,
            scroll_filter=models.Filter(
                must=[models.FieldCondition(key="document_id", match=models.MatchValue(value=str(doc_id)))]
            ),
            limit=20,
        )
        assert len(all_points) == 1
        assert all_points[0].payload["is_live"] is True
        assert all_points[0].payload["version"] > 1

        async def _verify_sql():
            async with async_session() as session:
                row = (await session.execute(select(Document).where(Document.id == doc_id))).scalars().first()
                assert row is not None
                assert row.status == DocumentStatus.ACTIVE
                assert row.is_live is True
                assert row.version > 1

        asyncio.run(_verify_sql())
    finally:
        asyncio.run(_cleanup())


@pytest.mark.asyncio
async def test_mark_document_failed_preserves_existing_live_vectors_on_reindex_failure(async_session_factory, tmp_path):
    """If reindexing a live document fails before activation, existing live v1 vectors must remain searchable."""
    qdrant = QdrantClient(":memory:")
    doc_id = uuid.uuid4()
    _index_dummy_live_v1(qdrant, doc_id, version=1)

    async with async_session_factory() as session:
        doc = Document(
            id=doc_id,
            filename=f"fail_reindex_{doc_id.hex[:6]}.md",
            file_hash=f"hash_{uuid.uuid4().hex}",
            title="Fail Safe Doc",
            department="Engineering",
            clearance_level=ClearanceLevel.INTERNAL,
            status=DocumentStatus.UPDATING,
            version=1,
            is_live=True,
            storage_path=str(tmp_path / "missing.md"),
        )
        session.add(doc)
        await session.commit()

        try:
            with patch("backend.db.qdrant.get_qdrant_client", return_value=qdrant):
                await mark_document_failed(session, doc_id, RuntimeError("Worker failed during reindex"))

            refreshed = (await session.execute(select(Document).where(Document.id == doc_id))).scalars().first()
            assert refreshed is not None
            assert refreshed.status == DocumentStatus.UPDATE_FAILED
            assert refreshed.is_live is True
            assert _count_live_points(qdrant, doc_id, version=1) == 1
        finally:
            row = (await session.execute(select(Document).where(Document.id == doc_id))).scalars().first()
            if row is not None:
                await session.delete(row)
                await session.commit()


@pytest.mark.asyncio
async def test_sweeper_does_not_purge_live_vectors_while_doc_is_updating(async_session_factory):
    """Reverse pass must not treat live vectors of an UPDATING zero-downtime reindex document as orphans."""
    doc_id = uuid.uuid4()
    async with async_session_factory() as session:
        doc = Document(
            id=doc_id,
            filename=f"updating_live_{doc_id.hex[:6]}.md",
            file_hash=f"hash_{uuid.uuid4().hex}",
            title="Updating Live Doc",
            department="Engineering",
            clearance_level=ClearanceLevel.INTERNAL,
            status=DocumentStatus.UPDATING,
            version=1,
            is_live=True,
        )
        session.add(doc)
        await session.commit()

        mock_redis = AsyncMock()
        mock_redis.set.return_value = True
        mock_qdrant = MagicMock()
        count_res = MagicMock()
        count_res.count = 1
        mock_qdrant.count.return_value = count_res
        # Vectors for every live document (the forward pass reads this same scroll)
        live_ids = (await session.execute(select(Document.id).where(Document.is_live == True))).scalars().all()  # noqa: E712
        mock_qdrant.scroll.return_value = (
            [MagicMock(id=f"live-pt-{i}", payload={"doc_id": str(i)}) for i in live_ids],
            None,
        )

        try:
            with patch("backend.worker.sweeper.get_redis_client", return_value=mock_redis):
                res = await run_reconciliation_sweeper(session, mock_qdrant)

            assert res["status"] == "SUCCESS"
            assert res["orphan_points_purged"] == 0
            mock_qdrant.delete.assert_not_called()
        finally:
            row = (await session.execute(select(Document).where(Document.id == doc_id))).scalars().first()
            if row is not None:
                await session.delete(row)
                await session.commit()
