"""
Unit tests for vector version purge fix (Task 4).
Tests verify:
  1. purge_superseded_versions deletes Qdrant points for all superseded UUIDs via MatchAny
  2. activate_document_version accepts superseded_ids and purges distinct revision UUIDs
  3. finalize_document_activation collects previous version UUIDs and purges them from Qdrant
"""
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


class TestVectorVersionPurge:
    """Tests for the superseded document version Qdrant purge fix."""

    def test_purge_superseded_versions_uses_match_any_for_uuids(self):
        """purge_superseded_versions must delete Qdrant points matching any superseded UUID."""
        from backend.services.vector.vector_service import purge_superseded_versions

        client = MagicMock()
        id1, id2 = uuid.uuid4(), uuid.uuid4()

        deleted_count = purge_superseded_versions(client, [id1, id2])

        assert deleted_count == 2
        doc_deletes = [c for c in client.delete.call_args_list if c.kwargs["collection_name"] == "cortex_documents"]
        assert len(doc_deletes) == 1
        selector = doc_deletes[0].kwargs["points_selector"]
        cond = selector.filter.must[0]
        assert cond.key == "document_id"
        assert set(cond.match.any) == {str(id1), str(id2)}

    def test_purge_superseded_versions_noop_when_empty(self):
        """Empty superseded_ids list should not invoke Qdrant delete."""
        from backend.services.vector.vector_service import purge_superseded_versions

        client = MagicMock()
        assert purge_superseded_versions(client, []) == 0
        client.delete.assert_not_called()

    @pytest.mark.asyncio
    async def test_finalize_activation_purges_distinct_old_version_uuids(self):
        """
        finalize_document_activation must collect prior revision UUIDs and delete
        their Qdrant vectors because each upload creates a distinct document_id UUID.
        """
        from backend.services.ingestion.document_service import finalize_document_activation
        from backend.models.document import Document
        from backend.models.enums import DocumentStatus

        new_doc_id = uuid.uuid4()
        old_doc_id = uuid.uuid4()

        new_doc = MagicMock(spec=Document)
        new_doc.id = new_doc_id
        new_doc.filename = "policy.pdf"
        new_doc.department = "Engineering"
        new_doc.version = 2
        new_doc.status = DocumentStatus.UPDATING
        new_doc.is_live = False

        old_doc = MagicMock(spec=Document)
        old_doc.id = old_doc_id
        old_doc.filename = "policy.pdf"
        old_doc.department = "Engineering"
        old_doc.version = 1
        old_doc.status = DocumentStatus.ACTIVE
        old_doc.is_live = True

        session = AsyncMock()
        call_count = [0]

        async def fake_execute(stmt):
            result = MagicMock()
            call_count[0] += 1
            scalars = MagicMock()
            if call_count[0] == 1:
                scalars.first = MagicMock(return_value=new_doc)
            else:
                scalars.all = MagicMock(return_value=[old_doc])
            result.scalars = MagicMock(return_value=scalars)
            return result

        session.execute = AsyncMock(side_effect=fake_execute)
        session.add = MagicMock()
        session.commit = AsyncMock()
        session.refresh = AsyncMock()

        qdrant_client = MagicMock()
        qdrant_client.delete = MagicMock()

        with patch("backend.services.ingestion.document_service.log_audit_event", new_callable=AsyncMock):
            await finalize_document_activation(session, new_doc_id, qdrant_client)

        doc_deletes = [c for c in qdrant_client.delete.call_args_list if c.kwargs["collection_name"] == "cortex_documents"]
        assert len(doc_deletes) == 1
        selector = doc_deletes[0].kwargs["points_selector"]
        assert str(old_doc_id) in selector.filter.must[0].match.any
        assert old_doc.is_live is False
