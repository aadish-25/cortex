"""
Regression tests for Issue 3: Retrieval-side max-version deduplication and
immediate superseded_ids propagation during version activation.

Tests must fail on pre-fix code and pass after Fix 3.
"""
import io
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from qdrant_client import models

from backend.models.document import Document
from backend.models.enums import ClearanceLevel, DocumentStatus, Role
from backend.models.user import User
from backend.services.ingestion.chunking_service import DocumentChunk, stamp_identity_header
from backend.services.ingestion.ingestion_service import ParsedSection
from backend.services.retrieval.retrieval_service import reciprocal_rank_fusion


def _make_hit(point_id: str, doc_id: str, version: int, text: str, title: str = "Travel Policy", department: str = "Engineering", chunk_index: int = 0):
    hit = MagicMock()
    hit.id = point_id
    hit.payload = {
        "document_id": doc_id,
        "doc_id": doc_id,
        "chunk_index": chunk_index,
        "version": version,
        "department": department,
        "clearance_level": "Internal",
        "section": "Meals",
        "citation": f"[{title}, Section: Meals]",
        "text": text,
        "stamped_content": stamp_identity_header(title, version, department, "Meals", text),
        "is_live": True,
    }
    return hit


def test_rrf_deduplicates_same_document_id_keeping_highest_version():
    """If v1 and v2 points share document_id (delete failed/lagged), RRF must return only v2."""
    doc_id = str(uuid.uuid4())
    v1_hit = _make_hit("pt-v1", doc_id, 1, "Stale v1 meal cap Rs 1500")
    v2_hit = _make_hit("pt-v2", doc_id, 2, "Updated v2 meal cap Rs 2500")

    # Put stale v1 at rank 0 in both modalities so v1 would otherwise win RRF!
    results = reciprocal_rank_fusion(
        dense_hits=[v1_hit, v2_hit],
        sparse_hits=[v1_hit, v2_hit],
        top_k=10,
    )
    returned_versions = [r["version"] for r in results]
    assert returned_versions == [2], f"Expected only v2 chunk, got versions={returned_versions}"
    assert results[0]["text"] == "Updated v2 meal cap Rs 2500"


def test_rrf_keeps_all_chunks_from_same_highest_version():
    """Multiple distinct chunks from the highest version of the same document must all survive."""
    doc_id = str(uuid.uuid4())
    v1_c0 = _make_hit("pt-v1-0", doc_id, 1, "Old meal rule", chunk_index=0)
    v2_c0 = _make_hit("pt-v2-0", doc_id, 2, "New meal rule part 1", chunk_index=0)
    v2_c1 = _make_hit("pt-v2-1", doc_id, 2, "New meal rule part 2", chunk_index=1)

    results = reciprocal_rank_fusion(
        dense_hits=[v1_c0, v2_c0, v2_c1],
        sparse_hits=[v2_c1, v1_c0],
        top_k=10,
    )
    assert {r["id"] for r in results} == {"pt-v2-0", "pt-v2-1"}


def test_rrf_deduplicates_distinct_uuid_revisions_by_logical_document():
    """If v1 and v2 have distinct document_id UUIDs (failed purge_superseded_versions), only v2 survives."""
    old_doc_id = str(uuid.uuid4())
    new_doc_id = str(uuid.uuid4())
    v1_hit = _make_hit("old-uuid-pt", old_doc_id, 1, "Superseded v1 leave cap 18 days", title="HR Leave Policy", department="HR")
    v2_hit = _make_hit("new-uuid-pt", new_doc_id, 2, "Active v2 leave cap 24 days", title="HR Leave Policy", department="HR")

    results = reciprocal_rank_fusion(
        dense_hits=[v1_hit, v2_hit],
        sparse_hits=[v1_hit],
        top_k=10,
    )
    assert [r["document_id"] for r in results] == [new_doc_id]
    assert [r["version"] for r in results] == [2]


@pytest.mark.asyncio
async def test_upload_passes_superseded_ids_to_activate_document_version():
    """Replacement upload must forward prior revision UUIDs into activate_document_version."""
    from fastapi import UploadFile
    from backend.routers.documents import upload_document

    user = User(
        job_title="Tester", hashed_password="x",
        id=uuid.uuid4(),
        name="Admin",
        username="admin_vflip",
        email="aadishpcs@gmail.com",
        role=Role.ADMIN,
        department="Engineering",
        clearance_level=ClearanceLevel.CONFIDENTIAL,
    )
    old_id = uuid.uuid4()
    new_id = uuid.uuid4()
    new_doc = Document(
        id=new_id,
        title="Policy",
        filename="policy.md",
        file_hash="h2",
        department="Engineering",
        clearance_level=ClearanceLevel.INTERNAL,
        version=2,
        status=DocumentStatus.UPDATING,
        is_live=False,
    )

    session = AsyncMock()
    session.add = MagicMock()
    session.commit = AsyncMock()
    older_res = MagicMock()
    older_res.scalars.return_value.all.return_value = [old_id]
    session.execute = AsyncMock(return_value=older_res)

    async def fake_to_thread(fn, *args, **kwargs):
        return fn(*args, **kwargs)

    upload = UploadFile(filename="policy.md", file=io.BytesIO(b"# Policy v2\nUpdated"))

    with patch("backend.routers.documents.asyncio.to_thread", side_effect=fake_to_thread), \
         patch("backend.routers.documents.register_document_upload", new_callable=AsyncMock, return_value=(new_doc, True)), \
         patch("backend.routers.documents.persist_document_file", return_value=""), \
         patch("backend.routers.documents._enqueue_ingestion", return_value=None), \
         patch("backend.routers.documents.record_document_processing_log", new_callable=AsyncMock), \
         patch("backend.routers.documents.parse_file", return_value=[ParsedSection(text="Updated", section="Policy v2")]), \
         patch("backend.routers.documents.chunk_sections", return_value=[DocumentChunk(text="Updated", section="Policy v2", page_number=None, citation="[Policy]", stamped_content="[Document: Policy | Version: 2 | Department: Engineering | Section: Policy v2]\n\nUpdated")]), \
         patch("backend.routers.documents.get_qdrant_client", return_value=MagicMock()), \
         patch("backend.routers.documents.index_document_chunks", return_value=1), \
         patch("backend.routers.documents.activate_document_version") as mock_activate, \
         patch("backend.routers.documents.finalize_document_activation", new_callable=AsyncMock, return_value=new_doc):
        await upload_document(
            file=upload,
            department="Engineering",
            clearance_level=ClearanceLevel.INTERNAL,
            title="Policy",
            current_user=user,
            session=session,
        )

    mock_activate.assert_called_once()
    assert mock_activate.call_args.kwargs.get("superseded_ids") == [old_id]
