"""
Rebuild Qdrant document collection with BM25 `Modifier.IDF` and re-index all live documents.

Qdrant sparse index `modifier` is configured at collection creation time; after enabling
`Modifier.IDF` in `backend/db/qdrant.py`, run this script once to recreate `QDRANT_COLLECTION`
and re-embed every live SQL `Document` from its stored/sample source bytes.
"""
import asyncio
import logging
from pathlib import Path
import sys
from typing import Optional

from sqlmodel import select

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.core.config import settings
from backend.db.database import async_session, init_db
from backend.db.qdrant import get_qdrant_client, recreate_qdrant_collection
from backend.models.document import Document
from backend.services.ingestion.chunking_service import chunk_sections
from backend.services.ingestion.document_service import has_stored_source_file, read_stored_source_file
from backend.services.ingestion.ingestion_service import parse_file
from backend.services.vector.vector_service import index_document_chunks

logger = logging.getLogger(__name__)
SAMPLE_DOCS_DIR = BASE_DIR / "data" / "sample_documents"


def _load_document_bytes(doc: Document) -> Optional[bytes]:
    if has_stored_source_file(doc.storage_path):
        return read_stored_source_file(doc.storage_path)  # type: ignore[arg-type]
    sample_fallback = SAMPLE_DOCS_DIR / doc.filename
    if sample_fallback.is_file():
        return sample_fallback.read_bytes()
    return None


async def rebuild_live_collection(collection_name: Optional[str] = None) -> dict[str, int]:
    await init_db()
    target_collection = collection_name or settings.QDRANT_COLLECTION
    qdrant_client = get_qdrant_client()
    recreate_qdrant_collection(qdrant_client, collection_name=target_collection)

    reindexed_docs = 0
    total_chunks = 0
    skipped_missing_source = 0

    async with async_session() as session:
        res = await session.execute(select(Document).where(Document.is_live == True))  # noqa: E712
        live_docs = list(res.scalars().all())

    for doc in live_docs:
        raw_bytes = _load_document_bytes(doc)
        if not raw_bytes:
            skipped_missing_source += 1
            logger.warning("Skipping live document %s (%s): source bytes unavailable.", doc.id, doc.filename)
            continue

        sections = parse_file(doc.filename, raw_bytes)
        chunks = chunk_sections(
            sections=sections,
            title=doc.title,
            version=doc.version,
            department=doc.department,
        )
        if not chunks:
            skipped_missing_source += 1
            continue

        count = index_document_chunks(
            client=qdrant_client,
            document_id=doc.id,
            version=doc.version,
            department=doc.department,
            clearance_level=doc.clearance_level,
            chunks=chunks,
            is_live=True,
            collection_name=target_collection,
        )
        reindexed_docs += 1
        total_chunks += count

    return {
        "live_docs_found": len(live_docs),
        "reindexed_docs": reindexed_docs,
        "total_chunks": total_chunks,
        "skipped_missing_source": skipped_missing_source,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    summary = asyncio.run(rebuild_live_collection())
    print("Qdrant IDF rebuild complete:", summary)


if __name__ == "__main__":
    main()
