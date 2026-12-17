import asyncio
from datetime import datetime, timezone
import json
import logging
from typing import Any, Dict, List, Optional
import uuid
from fastapi import APIRouter, Depends, Header, HTTPException, Query, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator
from qdrant_client import QdrantClient
from sqlalchemy import func
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import col, delete, select, update

from backend.core.config import settings
from backend.core.model_catalog import is_selectable_model, selectable_models
from backend.core.request_limiter import enforce_chat_limit
from backend.core.security import get_current_user
from backend.db.database import get_db
from backend.db.qdrant import get_qdrant_client
from backend.models.chat import (
    Conversation,
    Message,
    MessageFeedback,
)
from backend.services.memory.memory_store import memory_store
from backend.models.query_quality import QueryQualityLog
from backend.models.enums import FeedbackCategory
from backend.models.user import User
from backend.models.pagination import PaginatedResponse
from backend.services.orchestration.chat_service import chat_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/chat", tags=["Chat"])


# ==========================================
# Request & Response Schemas
# ==========================================

def _validate_selected_model(value: Optional[str]) -> Optional[str]:
    if value is None or value == "":
        return None
    if not is_selectable_model(value):
        raise ValueError("selected_model is not one of the models offered by /api/v1/chat/available-models")
    return value


class ChatMessageRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=settings.MAX_CHAT_MESSAGE_CHARS, description="Raw user query text")
    conversation_id: Optional[uuid.UUID] = Field(default=None, description="Existing conversation session ID")
    selected_model: Optional[str] = Field(default=None, description="Dynamic model selection override (Decision D30)")
    message_id: Optional[uuid.UUID] = Field(
        default=None,
        description="F9: Client-supplied message_id for SSE reconnection. Must match the original stream's message_id to replay from the correct Redis buffer."
    )
    user_message_id: Optional[uuid.UUID] = Field(
        default=None,
        description="Optional client-supplied UUID for the newly created user message."
    )
    parent_message_id: Optional[uuid.UUID] = Field(
        default=None,
        description="Active parent assistant message ID this turn replies to for tree branching."
    )
    edit_message_id: Optional[uuid.UUID] = Field(
        default=None,
        description="Existing user message ID being edited to start an alternate branch."
    )

    _check_model = field_validator("selected_model")(classmethod(lambda cls, v: _validate_selected_model(v)))


class RegenerateRequest(BaseModel):
    message_id: uuid.UUID = Field(..., description="New assistant message ID used for SSE replay")
    selected_model: Optional[str] = None
    custom_instruction: Optional[str] = Field(default=None, max_length=2000)

    _check_model = field_validator("selected_model")(classmethod(lambda cls, v: _validate_selected_model(v)))


class FeedbackRequest(BaseModel):
    message_id: uuid.UUID = Field(..., description="ID of assistant message being evaluated")
    is_thumbs_up: bool = Field(..., description="True for positive feedback, False for negative")
    category: Optional[FeedbackCategory] = Field(default=None, description="Feedback issue category")
    comment: Optional[str] = Field(default=None, max_length=1000, description="Optional employee feedback comment")


class ConversationRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    user_id: uuid.UUID
    title: str
    summary: Optional[str] = None
    created_at: datetime
    updated_at: datetime


class ConversationUpdate(BaseModel):
    title: str = Field(min_length=1, max_length=200)


class UserMessageFeedback(BaseModel):
    is_thumbs_up: bool
    category: Optional[FeedbackCategory] = None
    comment: Optional[str] = None


class MessageRead(BaseModel):
    id: uuid.UUID
    conversation_id: uuid.UUID
    sender: str
    content: str
    citations: Optional[Any] = None
    variant_index: int
    parent_message_id: Optional[uuid.UUID] = None
    is_complete: bool = True
    latency_ms: Optional[float] = None
    user_feedback: Optional[UserMessageFeedback] = None
    created_at: datetime


class ModelInfo(BaseModel):
    id: str
    name: str
    provider: str
    context_window: int
    is_free: bool
    badge: str
    description: str


# ==========================================
# Endpoints
# ==========================================

@router.post("/message")
async def send_chat_message(
    payload: ChatMessageRequest,
    last_event_id: Optional[str] = Header(None, alias="Last-Event-ID"),
    db_session: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Primary Streaming Conversational Endpoint (Decision D17).
    Returns real-time Server-Sent Events (SSE) emitting:
      - 'step': Execution progress notifications
      - 'token': Incremental streaming text chunks
      - 'citations': Verified document source citations
      - 'action_card': HITL ActionDraft if ticket proposed
      - 'done': Final message ID and conversation ID
    Supports reconnection replay from Redis Stream buffer via 'Last-Event-ID'.
    """
    # Only a true reconnect (Last-Event-ID *and* the message being replayed) skips the limit;
    # anything else runs a full new turn in stream_chat_turn and must count against it.
    is_replay = bool(last_event_id and payload.message_id)
    if not is_replay:
        await enforce_chat_limit(str(current_user.id))
    client = get_qdrant_client()
    if payload.conversation_id:
        owner_result = await db_session.execute(
            select(Conversation).where(
                Conversation.id == payload.conversation_id,
                Conversation.user_id == current_user.id,
            )
        )
        if owner_result.scalar_one_or_none() is None:
            raise HTTPException(status_code=404, detail="Conversation not found")

    stream_generator = chat_service.stream_chat_turn(
        session=db_session,
        client=client,
        user=current_user,
        user_message=payload.message,
        conversation_id=payload.conversation_id,
        selected_model=payload.selected_model,
        message_id=payload.message_id,
        last_event_id=last_event_id,
        parent_message_id=payload.parent_message_id,
        edit_message_id=payload.edit_message_id,
        client_user_message_id=payload.user_message_id,
    )

    return StreamingResponse(
        stream_generator,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/conversations", response_model=PaginatedResponse[ConversationRead])
async def list_user_conversations(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=30, ge=1, le=100),
    search: Optional[str] = Query(default=None, max_length=160),
    db_session: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Lists the authenticated user's conversations using offset pagination."""
    conditions = [Conversation.user_id == current_user.id]
    if search:
        conditions.append(Conversation.title.ilike(f"%{search.strip()}%"))
    total = int((await db_session.execute(select(func.count(Conversation.id)).where(*conditions))).scalar_one() or 0)
    stmt = (
        select(Conversation)
        .where(*conditions)
        .order_by(col(Conversation.updated_at).desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
    )
    result = await db_session.execute(stmt)
    return PaginatedResponse[ConversationRead](
        items=[ConversationRead.model_validate(item) for item in result.scalars().all()],
        page=page,
        page_size=page_size,
        total=total,
        total_pages=(total + page_size - 1) // page_size,
    )


@router.patch("/conversations/{conversation_id}", response_model=ConversationRead)
async def update_conversation(
    conversation_id: uuid.UUID,
    payload: ConversationUpdate,
    db_session: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    stmt = select(Conversation).where(
        (Conversation.id == conversation_id) & (Conversation.user_id == current_user.id)
    )
    res = await db_session.execute(stmt)
    conv = res.scalar_one_or_none()
    if not conv:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found or access denied")
    conv.title = payload.title.strip()
    conv.updated_at = datetime.now(timezone.utc)
    db_session.add(conv)
    await db_session.commit()
    await db_session.refresh(conv)
    return ConversationRead.model_validate(conv)


@router.delete("/conversations/{conversation_id}")
async def delete_conversation(
    conversation_id: uuid.UUID,
    db_session: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    stmt = select(Conversation).where(
        (Conversation.id == conversation_id) & (Conversation.user_id == current_user.id)
    )
    res = await db_session.execute(stmt)
    conv = res.scalar_one_or_none()
    if not conv:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found or access denied")

    # 1. Nullify references in query_quality_metrics to preserve telemetry while unblocking deletion
    await db_session.execute(
        update(QueryQualityLog)
        .where(QueryQualityLog.conversation_id == conversation_id)
        .values(conversation_id=None)
    )

    # 2-3. Memory owns its table: it clears its own links to this conversation and its messages.
    msg_ids = (await db_session.execute(select(Message.id).where(Message.conversation_id == conversation_id))).scalars().all()
    await memory_store.detach_conversation(db_session, conversation_id, msg_ids)
    if msg_ids:
        # Break self-referencing message chains before deleting messages
        await db_session.execute(
            update(Message)
            .where(Message.conversation_id == conversation_id)
            .values(parent_message_id=None)
        )
        # Delete message feedback and messages
        await db_session.execute(delete(MessageFeedback).where(MessageFeedback.message_id.in_(msg_ids)))
        await db_session.execute(delete(Message).where(Message.conversation_id == conversation_id))

    # 4. Safely delete the conversation row
    await db_session.delete(conv)
    await db_session.commit()
    return {"status": "success", "message": "Conversation deleted successfully"}


@router.get("/conversations/{conversation_id}/messages", response_model=PaginatedResponse[MessageRead])
async def get_conversation_messages(
    conversation_id: uuid.UUID,
    page: int = Query(default=1, ge=1, description="Page 1 contains the newest messages"),
    page_size: int = Query(default=40, ge=1, le=100),
    db_session: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Returns a chronological page of messages; page 1 is the newest slice."""
    conv_stmt = select(Conversation).where(
        (Conversation.id == conversation_id) & (Conversation.user_id == current_user.id)
    )
    conv_res = await db_session.execute(conv_stmt)
    if not conv_res.scalar_one_or_none():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found or access denied")

    total = int((await db_session.execute(
        select(func.count(Message.id)).where(Message.conversation_id == conversation_id)
    )).scalar_one() or 0)
    stmt = (
        select(Message)
        .where(Message.conversation_id == conversation_id)
        .order_by(col(Message.created_at).desc(), col(Message.id).desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
    )
    res = await db_session.execute(stmt)
    messages = list(reversed(res.scalars().all()))

    feedback_by_msg: Dict[uuid.UUID, MessageFeedback] = {}
    msg_ids = [m.id for m in messages]
    if msg_ids:
        fb_res = await db_session.execute(
            select(MessageFeedback).where(
                col(MessageFeedback.message_id).in_(msg_ids),
                MessageFeedback.user_id == current_user.id,
            )
        )
        for fb in fb_res.scalars().all():
            feedback_by_msg[fb.message_id] = fb

    results: List[MessageRead] = []
    for m in messages:
        cites: Optional[List[str]] = None
        if m.citations:
            try:
                cites = json.loads(m.citations)
            except Exception:
                cites = [m.citations]
        fb_row = feedback_by_msg.get(m.id)
        results.append(MessageRead(
            id=m.id,
            conversation_id=m.conversation_id,
            sender=m.sender,
            content=m.content,
            citations=cites,
            variant_index=m.variant_index,
            parent_message_id=m.parent_message_id,
            is_complete=m.is_complete,
            latency_ms=m.latency_ms,
            user_feedback=UserMessageFeedback(
                is_thumbs_up=fb_row.is_thumbs_up,
                category=fb_row.category,
                comment=fb_row.comment,
            ) if fb_row else None,
            created_at=m.created_at,
        ))
    return PaginatedResponse[MessageRead](
        items=results,
        page=page,
        page_size=page_size,
        total=total,
        total_pages=(total + page_size - 1) // page_size,
    )


@router.post("/messages/{assistant_message_id}/regenerate")
async def regenerate_assistant_message(
    assistant_message_id: uuid.UUID,
    payload: RegenerateRequest,
    last_event_id: Optional[str] = Header(None, alias="Last-Event-ID"),
    db_session: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Generate another assistant variant linked to the original user turn."""
    # Only a true reconnect (Last-Event-ID *and* the message being replayed) skips the limit;
    # anything else runs a full new turn in stream_chat_turn and must count against it.
    is_replay = bool(last_event_id and payload.message_id)
    if not is_replay:
        await enforce_chat_limit(str(current_user.id))
    target_result = await db_session.execute(
        select(Message).where(Message.id == assistant_message_id, Message.sender == "assistant")
    )
    target = target_result.scalar_one_or_none()
    if target is None:
        raise HTTPException(status_code=404, detail="Assistant message not found")

    conversation_result = await db_session.execute(
        select(Conversation).where(
            Conversation.id == target.conversation_id,
            Conversation.user_id == current_user.id,
        )
    )
    conversation = conversation_result.scalar_one_or_none()
    if conversation is None:
        raise HTTPException(status_code=404, detail="Assistant message not found")

    parent = None
    if target.parent_message_id:
        parent_result = await db_session.execute(
            select(Message).where(
                Message.id == target.parent_message_id,
                Message.conversation_id == conversation.id,
                Message.sender == "user",
            )
        )
        parent = parent_result.scalar_one_or_none()
    if parent is None:
        parent_result = await db_session.execute(
            select(Message)
            .where(
                Message.conversation_id == conversation.id,
                Message.sender == "user",
                Message.created_at < target.created_at,
            )
            .order_by(col(Message.created_at).desc())
            .limit(1)
        )
        parent = parent_result.scalar_one_or_none()
    if parent is None:
        raise HTTPException(status_code=409, detail="Original user turn could not be resolved")

    # Backfill parent linkage for assistant messages created before variants were enabled.
    target.parent_message_id = parent.id
    target.variant_index = max(1, target.variant_index)
    db_session.add(target)
    await db_session.commit()

    variants_result = await db_session.execute(
        select(func.max(Message.variant_index)).where(
            Message.conversation_id == conversation.id,
            Message.sender == "assistant",
            Message.parent_message_id == parent.id,
        )
    )
    next_variant = int(variants_result.scalar_one() or 1) + 1

    effective_prompt = parent.content
    if payload.custom_instruction and payload.custom_instruction.strip():
        effective_prompt = f"{parent.content}\n\n[Regeneration request modification: {payload.custom_instruction.strip()}]"

    stream_generator = chat_service.stream_chat_turn(
        session=db_session,
        client=get_qdrant_client(),
        user=current_user,
        user_message=effective_prompt,
        conversation_id=conversation.id,
        message_id=payload.message_id,
        selected_model=payload.selected_model,
        last_event_id=last_event_id,
        append_user_message=False,
        parent_message_id=parent.id,
        variant_index=next_variant,
        branch_leaf_id=parent.id,
    )
    return StreamingResponse(
        stream_generator,
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
    )


@router.post("/feedback", status_code=status.HTTP_201_CREATED)
async def submit_message_feedback(
    payload: FeedbackRequest,
    db_session: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Persists user thumbs up / down evaluation and optional comments for quality audits.
    """
    # Verify target message exists
    msg_stmt = select(Message).where(Message.id == payload.message_id)
    msg_res = await db_session.execute(msg_stmt)
    msg = msg_res.scalar_one_or_none()
    if not msg:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Target message not found",
        )
    owner_stmt = select(Conversation).where(
        Conversation.id == msg.conversation_id,
        Conversation.user_id == current_user.id,
    )
    owner_res = await db_session.execute(owner_stmt)
    if msg.sender != "assistant" or owner_res.scalar_one_or_none() is None:
        # Do not disclose whether another user's message exists.
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Target message not found")

    existing_result = await db_session.execute(
        select(MessageFeedback).where(
            MessageFeedback.message_id == payload.message_id,
            MessageFeedback.user_id == current_user.id,
        )
    )
    feedback = existing_result.scalar_one_or_none()
    updated = feedback is not None
    if feedback is None:
        feedback = MessageFeedback(
            id=uuid.uuid4(),
            message_id=payload.message_id,
            user_id=current_user.id,
            is_thumbs_up=payload.is_thumbs_up,
            category=payload.category,
            comment=payload.comment,
            created_at=datetime.now(timezone.utc),
        )
    else:
        feedback.is_thumbs_up = payload.is_thumbs_up
        feedback.category = payload.category
        feedback.comment = payload.comment
    db_session.add(feedback)
    await db_session.commit()
    await db_session.refresh(feedback)
    return {
        "status": "success",
        "feedback_id": str(feedback.id),
        "updated": updated,
        "message": "Feedback recorded successfully",
    }


@router.delete("/feedback/{message_id}")
async def delete_message_feedback(
    message_id: uuid.UUID,
    db_session: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Allows removing previously submitted thumbs up or down evaluation."""
    stmt = select(MessageFeedback).where(
        MessageFeedback.message_id == message_id,
        MessageFeedback.user_id == current_user.id,
    )
    res = await db_session.execute(stmt)
    feedback = res.scalar_one_or_none()
    if feedback:
        await db_session.delete(feedback)
        await db_session.commit()
    return {"status": "success", "message": "Feedback removed"}


@router.get("/available-models", response_model=List[ModelInfo])
async def list_available_models(
    current_user: User = Depends(get_current_user),
):
    """Models the UI picker may offer. Requests naming any other model are rejected (422)."""
    return [ModelInfo(**item) for item in selectable_models()]


class ConnectorInfo(BaseModel):
    name: str
    label: str
    configured: bool
    enabled: bool = True
    available: bool


@router.get("/connectors", response_model=List[ConnectorInfo])
async def list_connectors(
    current_user: User = Depends(get_current_user),
):
    """Connectors the chat box may offer as @mentions. `available` = set up and allowed for this user;
    the UI offers and highlights only those. No credential or setting value is returned."""
    from backend.services.executors import available_connectors
    from backend.services.integrations.connector_store import connector_store

    await connector_store.refresh()
    return [ConnectorInfo(**item) for item in available_connectors(current_user)]


# Memory endpoints live in backend/routers/memories.py (/api/v1/chat/memories)

# ===========================================================================
# Evidence Drawer Context Endpoint (PRD Section 10.3)
# ===========================================================================

class EvidenceChunk(BaseModel):
    text: str
    citation: str
    section: str
    filename: Optional[str] = None
    title: Optional[str] = None
    department: Optional[str] = None
    version: Optional[int] = None


class EvidenceContext(BaseModel):
    target: EvidenceChunk
    preceding: Optional[EvidenceChunk] = None
    succeeding: Optional[EvidenceChunk] = None


def _user_can_read_evidence(payload: Dict[str, Any], user: User) -> bool:
    """Fail-closed document RBAC check for evidence reads."""
    from backend.models.enums import CLEARANCE_RANK, ClearanceLevel, Role

    if payload.get("is_live") is not True:
        return False
    if user.role == Role.ADMIN:
        return True
    raw_clearance = payload.get("clearance_level")
    try:
        document_clearance = ClearanceLevel(raw_clearance)
    except (TypeError, ValueError):
        return False
    if document_clearance == ClearanceLevel.PUBLIC:
        return True
    department = payload.get("department")
    if not department or department != user.department:
        return False
    return CLEARANCE_RANK.get(user.clearance_level, 0) >= CLEARANCE_RANK.get(document_clearance, 999)


@router.get("/evidence/{evidence_id}", response_model=EvidenceContext)
async def get_evidence_context(
    evidence_id: str,
    current_user: User = Depends(get_current_user),
    db_session: AsyncSession = Depends(get_db),
):
    """Resolve a signed, user-bound evidence reference into structured passage + context."""
    from qdrant_client import models as qdrant_models
    from backend.core.config import settings as cfg
    from backend.core.evidence_tokens import read_evidence_token
    from backend.db.qdrant import get_qdrant_client
    from backend.models.document import Document

    try:
        point_id = read_evidence_token(evidence_id, current_user.id)
    except ValueError:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Evidence not found")

    client = get_qdrant_client()
    try:
        points = await asyncio.to_thread(
            client.retrieve,
            collection_name=cfg.QDRANT_COLLECTION,
            ids=[point_id],
            with_payload=True,
            with_vectors=False,
        )
    except Exception:
        logger.exception("Evidence retrieval failed")
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Evidence is temporarily unavailable")

    if not points:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Evidence not found")
    target_point = points[0]
    payload = target_point.payload or {}
    if not _user_can_read_evidence(payload, current_user):
        # Same response for missing and unauthorized evidence prevents existence probing.
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Evidence not found")

    document_id = payload.get("document_id") or payload.get("doc_id")
    doc_filename = payload.get("filename")
    doc_title = payload.get("title")
    doc_dept = payload.get("department")
    doc_version = payload.get("version")
    if document_id and not doc_filename:
        try:
            doc_uuid = uuid.UUID(str(document_id))
            doc_res = await db_session.execute(
                select(Document.filename, Document.title, Document.department, Document.version).where(Document.id == doc_uuid)
            )
            doc_row = doc_res.first()
            if doc_row:
                doc_filename = doc_row[0]
                doc_title = doc_title or doc_row[1]
                doc_dept = doc_dept or doc_row[2]
                doc_version = doc_version if doc_version is not None else doc_row[3]
        except (ValueError, Exception):
            pass

    target = EvidenceChunk(
        text=payload.get("text", ""),
        citation=payload.get("citation", ""),
        section=payload.get("section", ""),
        filename=doc_filename,
        title=doc_title,
        department=doc_dept,
        version=doc_version,
    )
    preceding = None
    succeeding = None
    chunk_index = payload.get("chunk_index")

    if document_id is not None and isinstance(chunk_index, int):
        for offset, direction in ((-1, "preceding"), (1, "succeeding")):
            try:
                scroll_res = await asyncio.to_thread(
                    client.scroll,
                    collection_name=cfg.QDRANT_COLLECTION,
                    scroll_filter=qdrant_models.Filter(
                        must=[
                            qdrant_models.FieldCondition(
                                key="document_id",
                                match=qdrant_models.MatchValue(value=str(document_id)),
                            ),
                            qdrant_models.FieldCondition(
                                key="chunk_index",
                                match=qdrant_models.MatchValue(value=chunk_index + offset),
                            ),
                            qdrant_models.FieldCondition(
                                key="is_live",
                                match=qdrant_models.MatchValue(value=True),
                            ),
                        ]
                    ),
                    limit=1,
                    with_payload=True,
                    with_vectors=False,
                )
                neighbours = scroll_res[0] if scroll_res else []
                if not neighbours:
                    continue
                neighbour_payload = neighbours[0].payload or {}
                if not _user_can_read_evidence(neighbour_payload, current_user):
                    continue
                chunk = EvidenceChunk(
                    text=neighbour_payload.get("text", ""),
                    citation=neighbour_payload.get("citation", ""),
                    section=neighbour_payload.get("section", ""),
                )
                if direction == "preceding":
                    preceding = chunk
                else:
                    succeeding = chunk
            except Exception:
                logger.warning("Adjacent evidence lookup failed", exc_info=True)

    return EvidenceContext(target=target, preceding=preceding, succeeding=succeeding)
