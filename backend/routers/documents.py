import logging
import asyncio
from typing import List, Optional
import uuid
from urllib.parse import quote
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Response, UploadFile, status
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import func
from sqlmodel import col, select

from backend.core.security import get_current_user, require_document_manager
from backend.db.database import get_db
from backend.db.qdrant import get_qdrant_client
from backend.models.document import Document, DocumentRead
from backend.models.enums import ClearanceLevel, DocumentStatus, Role
from backend.models.pagination import PaginatedResponse
from backend.models.user import User
from backend.services.ingestion.chunking_service import chunk_sections
from backend.services.ingestion.document_service import (
    delete_document,
    finalize_document_activation,
    has_stored_source_file,
    persist_document_file,
    read_stored_source_file,
    record_document_processing_log,
    get_document_by_id,
    list_documents_for_user_page,
    mark_document_failed,
    register_document_upload,
)
from backend.services.ingestion.ingestion_service import parse_file
from backend.services.vector.vector_service import (
    activate_document_version,
    index_document_chunks,
)

router = APIRouter(prefix="/api/v1/documents", tags=["documents"])

SUPPORTED_EXTENSIONS = {".md", ".docx", ".pdf", ".txt"}
MAX_DOCUMENT_BYTES = 25 * 1024 * 1024


class DocumentUploadResponse(BaseModel):
    document: DocumentRead
    chunks_indexed: int
    is_new_version: bool


class DeleteDocumentResponse(BaseModel):
    status: str
    id: uuid.UUID


def _enqueue_ingestion(document_id: uuid.UUID) -> Optional[str]:
    """Queues indexing of a stored document on the Celery worker. Returns the job id, or None if the queue is unreachable."""
    try:
        from backend.worker.tasks import reindex_document_task

        task = reindex_document_task.delay(str(document_id))
        return str(getattr(task, "id", "") or "queued")
    except Exception as exc:
        logging.getLogger(__name__).warning("Ingestion queue unavailable for %s (%s); indexing inline.", document_id, exc)
        return None


@router.post("/upload", response_model=DocumentUploadResponse, status_code=status.HTTP_201_CREATED)
async def upload_document(
    file: UploadFile = File(...),
    department: str = Form(...),
    clearance_level: ClearanceLevel = Form(default=ClearanceLevel.INTERNAL),
    title: Optional[str] = Form(default=None),
    current_user: User = Depends(require_document_manager),
    session: AsyncSession = Depends(get_db),
):
    """
    Multipart document ingestion pipeline (Phase 2.4):
    1. Validates file format and department permissions (Manager scoped to own dept, Admin unscoped).
    2. SHA-256 byte deduplication (Decision D5): Rejects exact duplicate bytes with 409.
    3. Staged DB registration: Creates row with is_live=False, status=UPDATING (Decision D4).
    4. Multi-format parsing (MD, DOCX, PDF, TXT) and heading extraction.
    5. Sliding window chunking (500 chars, 100 overlap) + D6 Identity Header stamping.
    6. FastEmbed vector generation (Dense 384d + Sparse BM25) and staged Qdrant indexing (is_live=False).
    7. Atomic switchover: Flips is_live=True and purges older version chunks.
    """
    # Manager RBAC guard: Managers can only upload documents for their own department
    if current_user.role == Role.MANAGER and current_user.department != department:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Managers can only upload documents for their own department ('{current_user.department}')",
        )

    # Validate file extension
    filename = file.filename or "uploaded_document"
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file format '{ext}'. Supported formats: {sorted(SUPPORTED_EXTENSIONS)}",
        )

    content = await file.read(MAX_DOCUMENT_BYTES + 1)
    if not content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty",
        )
    if len(content) > MAX_DOCUMENT_BYTES:
        raise HTTPException(status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, detail="Document exceeds the 25 MB upload limit")

    doc_title = title or filename.rsplit(".", 1)[0].replace("_", " ")

    # 1. Register in SQL database (handles SHA-256 deduplication and staged status)
    new_doc, is_new_version = await register_document_upload(
        session=session,
        filename=filename,
        content=content,
        department=department,
        clearance_level=clearance_level,
        title=doc_title,
    )
    new_doc.storage_path = await asyncio.to_thread(persist_document_file, new_doc.id, filename, content)
    session.add(new_doc)
    await session.commit()
    await record_document_processing_log(session, new_doc.id, "upload", "STARTED", "Source file stored; ingestion started.")

    # Parsing, embedding and indexing run on the Celery worker so the API process stays free.
    # The document stays UPDATING until the worker activates it (the admin table polls for that).
    if await asyncio.to_thread(_enqueue_ingestion, new_doc.id) is not None:
        await session.refresh(new_doc)
        return DocumentUploadResponse(
            document=DocumentRead.model_validate(new_doc).model_copy(update={"is_latest": True, "has_source_file": has_stored_source_file(new_doc.storage_path)}),
            chunks_indexed=0,
            is_new_version=is_new_version,
        )

    # Worker queue unreachable: ingest in this request instead so the upload still completes.
    try:
        # 2. Parse file sections off event loop
        sections = await asyncio.to_thread(parse_file, filename, content)

        # 3. Chunk sections with D6 Identity Header stamping off event loop
        chunks = await asyncio.to_thread(
            chunk_sections,
            sections=sections,
            title=new_doc.title,
            version=new_doc.version,
            department=new_doc.department,
        )

        # 4. FastEmbed ONNX inference + Staged Qdrant indexing offloaded to worker thread
        qdrant_client = get_qdrant_client()
        points_indexed = await asyncio.to_thread(
            index_document_chunks,
            client=qdrant_client,
            document_id=new_doc.id,
            version=new_doc.version,
            department=new_doc.department,
            clearance_level=new_doc.clearance_level,
            chunks=chunks,
            is_live=False,
        )

        # 5. Ordered switchover: Flip new version to is_live=True and purge older version chunks
        superseded_ids: Optional[List[uuid.UUID]] = None
        if is_new_version:
            from sqlmodel import select as sa_select
            from backend.models.document import Document as DocModel
            older_res = await session.execute(
                sa_select(DocModel.id)
                .where(DocModel.filename == new_doc.filename, DocModel.department == new_doc.department)
                .where(DocModel.id != new_doc.id)
            )
            superseded_ids = list(older_res.scalars().all()) or None

        await asyncio.to_thread(
            activate_document_version,
            client=qdrant_client,
            document_id=new_doc.id,
            active_version=new_doc.version,
            superseded_ids=superseded_ids,
        )

        # 6. Finalize in SQL database: Mark active and commit
        activated_doc = await finalize_document_activation(
            session, new_doc.id, qdrant_client=qdrant_client,
            superseded_already_purged=superseded_ids is not None,
        )

        return DocumentUploadResponse(
            document=DocumentRead.model_validate(activated_doc).model_copy(update={"is_latest": True, "has_source_file": has_stored_source_file(activated_doc.storage_path)}),
            chunks_indexed=points_indexed,
            is_new_version=is_new_version,
        )

    except Exception as exc:
        # Decision D4: Record failure and prevent partial search pollution
        logging.getLogger(__name__).exception("Document ingestion failed for %s", new_doc.id)
        await mark_document_failed(session, new_doc.id, exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Document ingestion failed. Check the file and try again; details are in the server log.",
        )


@router.get("/", response_model=PaginatedResponse[DocumentRead])
async def list_documents(
    department: Optional[str] = None,
    search: Optional[str] = Query(default=None, max_length=160),
    status_filter: Optional[DocumentStatus] = Query(default=None, alias="status"),
    clearance_level: Optional[ClearanceLevel] = Query(default=None, alias="clearance_level"),
    only_latest: Optional[bool] = Query(default=None),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=25, ge=1, le=100),
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
):
    """Paginated document directory with role-aware visibility and optional version grouping."""
    docs, total = await list_documents_for_user_page(
        session=session,
        user=current_user,
        department=department,
        search=search,
        status_filter=status_filter,
        clearance_filter=clearance_level,
        only_latest=bool(only_latest) if only_latest is not None else False,
        page=page,
        page_size=page_size,
    )
    # Latest version per (file, department), only for the files on this page (not the whole table)
    latest_versions: dict = {}
    if docs:
        latest_result = await session.execute(
            select(Document.filename, Document.department, func.max(Document.version))
            .where(
                col(Document.filename).in_({d.filename for d in docs}),
                col(Document.department).in_({d.department for d in docs}),
            )
            .group_by(Document.filename, Document.department)
        )
        latest_versions = {(filename, department): version for filename, department, version in latest_result.all()}
    return PaginatedResponse[DocumentRead](
        items=[DocumentRead.model_validate(d).model_copy(update={
            "is_latest": latest_versions.get((d.filename, d.department)) == d.version,
            "has_source_file": has_stored_source_file(d.storage_path),
        }) for d in docs],
        page=page,
        page_size=page_size,
        total=total,
        total_pages=(total + page_size - 1) // page_size,
    )


@router.get("/{doc_id}/versions", response_model=List[DocumentRead])
async def list_document_versions(
    doc_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
):
    """Returns all revisions and historical versions of the specified document."""
    target_doc = await get_document_by_id(session=session, doc_id=doc_id, user=current_user)
    stmt = (
        select(Document)
        .where(Document.filename == target_doc.filename, Document.department == target_doc.department)
        .order_by(Document.version.desc())
    )
    res = await session.execute(stmt)
    versions = res.scalars().all()
    max_ver = max(v.version for v in versions) if versions else target_doc.version
    return [
        DocumentRead.model_validate(v).model_copy(update={
            "is_latest": v.version == max_ver,
            "has_source_file": has_stored_source_file(v.storage_path),
        })
        for v in versions
    ]

_SOURCE_MEDIA_TYPES = {
    ".md": "text/markdown; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}


@router.get("/{doc_id}/file")
async def get_document_version_file(
    doc_id: uuid.UUID,
    current_user: User = Depends(require_document_manager),
    session: AsyncSession = Depends(get_db),
):
    """Returns the stored source file of exactly this document version (not the family's latest)."""
    doc = await get_document_by_id(session=session, doc_id=doc_id, user=current_user)
    if current_user.role == Role.MANAGER and doc.department != current_user.department:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Managers can only open documents belonging to their own department")
    if not has_stored_source_file(doc.storage_path):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="The source file for this version is no longer stored")
    try:
        content = await asyncio.to_thread(read_stored_source_file, doc.storage_path)  # type: ignore[arg-type]
    except Exception:
        logging.getLogger(__name__).exception("Could not read stored source for %s", doc.id)
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail="Could not read the stored source file for this version")
    stem, dot, ext = doc.filename.rpartition(".")
    extension = f".{ext.lower()}" if dot else ""
    download_name = f"{stem or doc.filename}_v{doc.version}{extension}"
    return Response(
        content=content,
        media_type=_SOURCE_MEDIA_TYPES.get(extension, "application/octet-stream"),
        headers={
            "Content-Disposition": f"inline; filename*=UTF-8''{quote(download_name)}",
            "Cache-Control": "no-store",
        },
    )


@router.get("/{doc_id}", response_model=DocumentRead)
async def get_document(
    doc_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
):
    """
    Retrieve single document details with 3D RBAC clearance check.
    """
    doc = await get_document_by_id(session=session, doc_id=doc_id, user=current_user)
    latest_result = await session.execute(
        select(func.max(Document.version)).where(Document.filename == doc.filename, Document.department == doc.department)
    )
    return DocumentRead.model_validate(doc).model_copy(update={
        "is_latest": latest_result.scalar_one() == doc.version,
        "has_source_file": has_stored_source_file(doc.storage_path),
    })


@router.delete("/{doc_id}", response_model=DeleteDocumentResponse)
async def remove_document(
    doc_id: uuid.UUID,
    current_user: User = Depends(require_document_manager),
    session: AsyncSession = Depends(get_db),
):
    """
    Permanently deletes a document from SQL and purges its vector points from Qdrant.
    Managers can only delete documents belonging to their department; Admins can delete any.
    """
    # Check permissions
    doc = await get_document_by_id(session=session, doc_id=doc_id, user=current_user)
    if current_user.role == Role.MANAGER and doc.department != current_user.department:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Managers can only delete documents belonging to their own department",
        )

    qdrant_client = get_qdrant_client()
    await delete_document(session=session, doc_id=doc_id, qdrant_client=qdrant_client)
    return DeleteDocumentResponse(status="deleted", id=doc_id)
