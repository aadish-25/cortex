from unittest.mock import patch

import pytest
from qdrant_client import QdrantClient

from backend.db.qdrant import init_qdrant_collection


@pytest.fixture
def inline_ingestion():
    """Uploads are parsed, embedded and activated inside the request, on an in-memory Qdrant.

    Without this the result depends on the machine: with Redis up and no Celery worker, an upload is
    queued and stays UPDATING. The queued path has its own test in tests/unit/test_async_ingestion.py.
    """
    client = QdrantClient(":memory:")
    init_qdrant_collection(client)
    with patch("backend.routers.documents._enqueue_ingestion", return_value=None), \
         patch("backend.routers.documents.get_qdrant_client", return_value=client):
        yield client
