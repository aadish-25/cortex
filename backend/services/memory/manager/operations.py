"""Applies one planned memory operation for its owner. The model plans; this code checks and writes."""

import logging
from typing import Dict, List, Optional
import uuid

from qdrant_client import QdrantClient
from sqlalchemy.ext.asyncio import AsyncSession

from backend.models.memory import (
    MemorySourceType,
    MemoryStatus,
    UserMemory,
    normalize_memory_category,
)
from backend.models.user import User
from backend.services.memory.manager.types import MEMORY_RETRIEVAL_THRESHOLD, MemoryCommandResult
from backend.services.memory.privacy_guard import validate_memory_content
from backend.services.memory.prompts import MemoryOpType, PlannedMemoryOperation
from backend.services.memory.store.repository import MemoryStore

logger = logging.getLogger(__name__)


# How many candidate memories a "which one?" delete question lists at most.
DELETE_CANDIDATE_LIMIT = 5


def _delete_candidates_question(candidates: List[UserMemory]) -> str:
    bullets = "\n".join(f"- **[{m.category}]** {m.content}" for m in candidates)
    return (
        "Which of these memories should I delete?\n"
        f"{bullets}\n"
        "Tell me which ones to remove, or say \"none\" to keep them all."
    )


async def execute_operation(
    store: MemoryStore,
    session: AsyncSession,
    client: Optional[QdrantClient],
    user: User,
    op: PlannedMemoryOperation,
    owned_by_id: Dict[str, UserMemory],
    conversation_id: Optional[uuid.UUID],
    message_id: Optional[uuid.UUID],
    result: MemoryCommandResult,
) -> None:
    if op.op == MemoryOpType.CLARIFY:
        result.actions_performed.append("CLARIFY")
        result.clarification_question = (
            op.clarification_question
            or "Could you clarify which specific memory you would like me to update or delete?"
        )
        return

    if op.op == MemoryOpType.RETRIEVE:
        result.actions_performed.append("RETRIEVE")
        norm_cat = normalize_memory_category(op.category) if op.category else None
        rows, _ = await store.list_memories(
            session=session,
            user_id=user.id,
            category=norm_cat,
            search=op.search_query,
            status=MemoryStatus.ACTIVE.value,
            limit=50,
            offset=0,
            with_total=False,
        )
        if not rows and op.search_query:
            sem_hits = await store.semantic_search(
                session=session,
                client=client,
                user_id=user.id,
                query=op.search_query,
                limit=10,
                threshold=MEMORY_RETRIEVAL_THRESHOLD,
                categories=[norm_cat] if norm_cat else None,
            )
            rows = [m for m, _ in sem_hits]
        result.retrieved.extend(store.serialize_memory(m) for m in rows)
        return

    if op.op == MemoryOpType.ADD:
        candidate = (op.content or "").strip()
        validation = validate_memory_content(candidate, is_explicit=True)
        if not validation.allowed:
            result.actions_performed.append("REJECTED")
            result.rejected.append({
                "content": candidate[:120],
                "reason": validation.rejection_reason or "Rejected by memory privacy policy.",
            })
            return

        resolved_cat = normalize_memory_category(op.category)

        created = await store.create_memory(
            session=session,
            client=client,
            user_id=user.id,
            content=validation.sanitized_content,
            category=resolved_cat,
            source_type=MemorySourceType.EXPLICIT_CHAT.value,
            confidence=1.0,
            source_conversation_id=conversation_id,
            source_message_id=message_id,
        )
        owned_by_id[str(created.id)] = created
        result.actions_performed.append("ADD")
        result.saved.append(store.serialize_memory(created))
        return

    if op.op in (MemoryOpType.UPDATE, MemoryOpType.SUPERSEDE):
        candidate = (op.content or "").strip()
        validation = validate_memory_content(candidate, is_explicit=True)
        if not validation.allowed:
            result.actions_performed.append("REJECTED")
            result.rejected.append({
                "content": candidate[:120],
                "reason": validation.rejection_reason or "Rejected by memory privacy policy.",
            })
            return

        # Only an explicit, owned target is ever overwritten. Without one the content is saved as a
        # new memory: guessing the "nearest" memory at a loose threshold overwrote unrelated facts.
        target: Optional[UserMemory] = next((owned_by_id[i] for i in op.target_memory_ids if i in owned_by_id), None)

        if target is not None:
            if op.op == MemoryOpType.SUPERSEDE:
                pair = await store.supersede_memory(
                    session=session,
                    client=client,
                    user_id=user.id,
                    old_memory_id=target.id,
                    new_content=validation.sanitized_content,
                    category=op.category or target.category,
                    source_type=MemorySourceType.EXPLICIT_CHAT.value,
                    confidence=1.0,
                    source_conversation_id=conversation_id,
                    source_message_id=message_id,
                )
                if pair:
                    old_m, new_m = pair
                    owned_by_id.pop(str(old_m.id), None)
                    owned_by_id[str(new_m.id)] = new_m
                    serialized = store.serialize_memory(new_m)
                    serialized["previous_text"] = old_m.content
                    result.actions_performed.append("UPDATE")
                    result.updated.append(serialized)
                    return
            else:
                old_text = target.content
                updated = await store.update_memory(
                    session=session,
                    client=client,
                    user_id=user.id,
                    memory_id=target.id,
                    new_content=validation.sanitized_content,
                    category=op.category or target.category,
                )
                if updated:
                    owned_by_id[str(updated.id)] = updated
                    serialized = store.serialize_memory(updated)
                    serialized["previous_text"] = old_text
                    result.actions_performed.append("UPDATE")
                    result.updated.append(serialized)
                    return

        resolved_cat = normalize_memory_category(op.category)

        created = await store.create_memory(
            session=session,
            client=client,
            user_id=user.id,
            content=validation.sanitized_content,
            category=resolved_cat,
            source_type=MemorySourceType.EXPLICIT_CHAT.value,
            confidence=1.0,
            source_conversation_id=conversation_id,
            source_message_id=message_id,
        )
        owned_by_id[str(created.id)] = created
        result.actions_performed.append("ADD")
        result.saved.append(store.serialize_memory(created))
        return

    if op.op == MemoryOpType.DELETE:
        result.actions_performed.append("DELETE")
        if op.delete_all:
            deleted_rows = await store.bulk_delete_memories(session=session, client=client, user_id=user.id, delete_all=True)
        else:
            valid_uuids = [owned_by_id[raw_id].id for raw_id in op.target_memory_ids if raw_id in owned_by_id]
            if valid_uuids:
                deleted_rows = await store.bulk_delete_memories(session=session, client=client, user_id=user.id, memory_ids=valid_uuids)
            elif op.search_query:
                # A delete that names no memory id never guesses: similarity alone cannot tell which
                # memory the user meant. List the closest candidates and ask; the user's answer comes
                # back next turn, when the planner can name the exact ids.
                hits = await store.semantic_search(
                    session=session,
                    client=client,
                    user_id=user.id,
                    query=op.search_query,
                    limit=DELETE_CANDIDATE_LIMIT,
                    threshold=MEMORY_RETRIEVAL_THRESHOLD,
                )
                candidates = [m for m, _ in hits]
                if candidates:
                    result.actions_performed[-1] = "CLARIFY"
                    result.clarification_question = _delete_candidates_question(candidates)
                deleted_rows = []
            elif op.category:
                # Never wipe a whole category from a guess: ask which memories to remove.
                result.actions_performed[-1] = "CLARIFY"
                result.clarification_question = (
                    f"Which of your {normalize_memory_category(op.category)} memories should I delete? "
                    "Name the ones to remove, or say \"delete all my memories\" to clear everything. "
                    "You can also remove them one by one on the Memories page."
                )
                deleted_rows = []
            else:
                deleted_rows = []

        for m in deleted_rows:
            owned_by_id.pop(str(m.id), None)
            result.deleted.append(store.serialize_memory(m))
