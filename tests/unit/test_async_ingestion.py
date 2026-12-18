"""
Unit tests for async ingestion offloading, batched updating policy probe SQL,
and paginated Qdrant sweeper scroll (Task 12).
"""
import asyncio
import io
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.models.document import Document
from backend.models.enums import ClearanceLevel, DocumentStatus, Role
from backend.models.user import User
from backend.services.ingestion.chunking_service import DocumentChunk
from backend.services.ingestion.ingestion_service import ParsedSection
from backend.services.retrieval.updating_policy_probe import probe_updating_policies
from backend.worker.sweeper import _scroll_all_points


def _queue_unavailable(_document_id):
    """Stands in for the Celery enqueue when the broker is down, forcing inline ingestion."""
    return None


class TestAsyncIngestionAndSweeper:
    """Verifies non-blocking ONNX/Qdrant thread offloading, single-query probe, and scroll pagination."""

    @pytest.mark.asyncio
    async def test_updating_policy_probe_batches_sql_query_no_n_plus_1(self):
        uid1, uid2, uid3 = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
        points = [
            MagicMock(payload={"document_id": str(uid1)}),
            MagicMock(payload={"document_id": str(uid2)}),
            MagicMock(payload={"document_id": str(uid3)}),
        ]
        search_res = MagicMock(points=points)
        client = MagicMock()
        client.query_points = MagicMock(return_value=search_res)

        matching_doc = Document(
            id=uid2,
            title="Workstation Policy",
            filename="ENG_Workstation.md",
            file_hash="hash_123",
            department="Engineering",
            clearance_level=ClearanceLevel.INTERNAL,
            version=2,
            status=DocumentStatus.UPDATING,
            is_live=False,
        )
        session = AsyncMock()
        res_mock = MagicMock()
        res_mock.scalars.return_value.all.return_value = [matching_doc]
        session.execute = AsyncMock(return_value=res_mock)

        user = User(
            job_title="Tester", hashed_password="x",
            name="Eng",
            username="eng_probe",
            email="aadishpcs@gmail.com",
            role=Role.EMPLOYEE,
            department="Engineering",
            clearance_level=ClearanceLevel.INTERNAL,
        )

        with patch(
            "backend.services.retrieval.updating_policy_probe.generate_dense_embeddings",
            return_value=[[0.1] * 384],
        ):
            notice = await probe_updating_policies(client, session, user, "workstation limit", top_k=3)

        assert notice is not None
        assert "Workstation Policy" in notice
        # Crucial N+1 check: despite 3 Qdrant points, only ONE batched SQL IN query executes
        assert session.execute.await_count == 1

    @pytest.mark.asyncio
    async def test_upload_offloads_blocking_steps_to_threads(self):
        from fastapi import UploadFile
        from backend.routers.documents import upload_document

        user = User(
            job_title="Tester", hashed_password="x",
            id=uuid.uuid4(),
            name="Admin",
            username="admin_upload",
            email="aadishpcs@gmail.com",
            role=Role.ADMIN,
            department="Engineering",
            clearance_level=ClearanceLevel.CONFIDENTIAL,
        )
        doc_id = uuid.uuid4()
        doc_obj = Document(
            id=doc_id,
            title="Test Policy",
            filename="policy.md",
            file_hash="h",
            department="Engineering",
            clearance_level=ClearanceLevel.INTERNAL,
            version=1,
            status=DocumentStatus.ACTIVE,
            is_live=True,
        )

        to_thread_calls = []

        async def track_to_thread(fn, *args, **kwargs):
            to_thread_calls.append(fn.__name__)
            return fn(*args, **kwargs)

        upload = UploadFile(filename="policy.md", file=io.BytesIO(b"# Heading\nPolicy content"))
        session = AsyncMock()
        session.add = MagicMock()
        session.commit = AsyncMock()

        with patch("backend.routers.documents.asyncio.to_thread", side_effect=track_to_thread), \
             patch("backend.routers.documents.register_document_upload", new_callable=AsyncMock, return_value=(doc_obj, False)), \
             patch("backend.routers.documents.persist_document_file", return_value="") as m_persist, \
             patch("backend.routers.documents._enqueue_ingestion", new=_queue_unavailable), \
             patch("backend.routers.documents.record_document_processing_log", new_callable=AsyncMock), \
             patch("backend.routers.documents.parse_file", return_value=[ParsedSection(text="Policy content", section="Heading")]) as m_parse, \
             patch("backend.routers.documents.chunk_sections", return_value=[DocumentChunk(text="Policy content", section="Heading", page_number=None, citation="[Test, Section: Heading]", stamped_content="Policy content")]) as m_chunk, \
             patch("backend.routers.documents.get_qdrant_client", return_value=MagicMock()), \
             patch("backend.routers.documents.index_document_chunks", return_value=1) as m_index, \
             patch("backend.routers.documents.activate_document_version") as m_activate, \
             patch("backend.routers.documents.finalize_document_activation", new_callable=AsyncMock, return_value=doc_obj):
            m_persist.__name__ = "persist_document_file"
            m_parse.__name__ = "parse_file"
            m_chunk.__name__ = "chunk_sections"
            m_index.__name__ = "index_document_chunks"
            m_activate.__name__ = "activate_document_version"
            resp = await upload_document(
                file=upload,
                department="Engineering",
                clearance_level=ClearanceLevel.INTERNAL,
                title="Test Policy",
                current_user=user,
                session=session,
            )

        assert resp.chunks_indexed == 1
        assert to_thread_calls == ["persist_document_file", "_queue_unavailable", "parse_file", "chunk_sections", "index_document_chunks", "activate_document_version"]

    @pytest.mark.asyncio
    async def test_upload_queues_indexing_on_worker_and_returns_at_once(self):
        from fastapi import UploadFile
        from backend.routers.documents import upload_document

        user = User(
            job_title="Tester", hashed_password="x",
            id=uuid.uuid4(),
            name="Admin",
            username="admin_queue",
            email="admin_queue@enterprise.local",
            role=Role.ADMIN,
            department="Engineering",
            clearance_level=ClearanceLevel.CONFIDENTIAL,
        )
        doc_obj = Document(
            id=uuid.uuid4(),
            title="Queued Policy",
            filename="queued.md",
            file_hash="q",
            department="Engineering",
            clearance_level=ClearanceLevel.INTERNAL,
            version=1,
            status=DocumentStatus.UPDATING,
            is_live=False,
        )
        session = AsyncMock()
        session.add = MagicMock()

        async def run_inline(fn, *args, **kwargs):
            return fn(*args, **kwargs)

        upload = UploadFile(filename="queued.md", file=io.BytesIO(b"# Heading\nQueued content"))
        with patch("backend.routers.documents.asyncio.to_thread", side_effect=run_inline), \
             patch("backend.routers.documents.register_document_upload", new_callable=AsyncMock, return_value=(doc_obj, False)), \
             patch("backend.routers.documents.persist_document_file", return_value=""), \
             patch("backend.routers.documents._enqueue_ingestion", return_value="job-1") as m_queue, \
             patch("backend.routers.documents.record_document_processing_log", new_callable=AsyncMock), \
             patch("backend.routers.documents.parse_file") as m_parse, \
             patch("backend.routers.documents.index_document_chunks") as m_index:
            resp = await upload_document(
                file=upload,
                department="Engineering",
                clearance_level=ClearanceLevel.INTERNAL,
                title="Queued Policy",
                current_user=user,
                session=session,
            )

        m_queue.assert_called_once_with(doc_obj.id)
        m_parse.assert_not_called()
        m_index.assert_not_called()
        assert resp.chunks_indexed == 0
        assert resp.document.status == DocumentStatus.UPDATING

    @pytest.mark.asyncio
    async def test_sweeper_scroll_follows_pagination_cursor_until_none(self):
        client = MagicMock()
        client.scroll = MagicMock(side_effect=[
            ([MagicMock(id="p1")], "cursor-2"),
            ([MagicMock(id="p2")], "cursor-3"),
            ([MagicMock(id="p3")], None),
        ])

        points = await _scroll_all_points(client, "cortex_documents")
        assert [p.id for p in points] == ["p1", "p2", "p3"]
        assert client.scroll.call_count == 3
