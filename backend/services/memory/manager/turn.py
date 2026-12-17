"""
One structured memory call per user turn.

The model reads the message once and returns a TurnMemoryDecision: explicit commands, facts
mentioned in passing, and answer-style changes. Code validates and applies each part. No regex
decides whether memory runs; the call runs for every new user turn.
"""

import logging
from typing import Any, Dict, List, Optional
import uuid

from qdrant_client import QdrantClient
from sqlalchemy.ext.asyncio import AsyncSession

from backend.models.memory import MemorySourceType, MemoryStatus, UserMemory, normalize_memory_category
from backend.models.user import User
from backend.services.memory.manager.operations import execute_operation
from backend.services.memory.manager.types import MemoryCommandResult, build_factual_summary, format_existing_memories
from backend.services.memory.privacy_guard import validate_memory_content
from backend.services.memory.prompts import (
    TURN_MEMORY_SYSTEM_PROMPT_V2,
    MemoryOpType,
    ReconcileAction,
    ReconcileActionType,
    TurnMemoryDecision,
)
from backend.services.memory.store.repository import MemoryStore
from backend.services.memory.style import (
    ResponseStyle,
    apply_style_update,
    describe_change,
    describe_style,
    load_response_style,
    save_response_style,
)

logger = logging.getLogger(__name__)

# How many active memories the model sees. Enough for ids in update/delete commands; the
# list is a cheap Postgres read, not a similarity search.
CONTEXT_MEMORY_LIMIT = 50


async def decide_turn(
    llm_gateway: Any,
    session: AsyncSession,
    user_id: uuid.UUID,
    user_message: str,
    active_memories: List[UserMemory],
    recent_user_message: Optional[str],
    style: Optional[ResponseStyle] = None,
) -> Optional[TurnMemoryDecision]:
    """The single structured LLM call. Returns None when no model is available or it fails."""
    if not llm_gateway.is_configured() or not (user_message or "").strip():
        return None
    if style is None:
        style = await load_response_style(session, user_id)
    prompt = (
        f"Previous User Message: {recent_user_message or '(none)'}\n\n"
        f"Current Answer Style: {describe_style(style)}\n\n"
        f"Existing Memories:\n{format_existing_memories(active_memories)}\n\n"
        f"Current User Message: {user_message}"
    )
    try:
        return await llm_gateway.generate_structured(
            prompt=prompt,
            response_model=TurnMemoryDecision,
            system_prompt=TURN_MEMORY_SYSTEM_PROMPT_V2,
            role="helper",
            temperature=0.0,
            user_id=user_id,
            session=session,
        )
    except Exception as exc:
        logger.warning("Memory turn call failed (%s); this turn changes no memory", exc)
        return None


async def process_turn(
    store: MemoryStore,
    llm_gateway: Any,
    session: AsyncSession,
    client: Optional[QdrantClient],
    user: User,
    user_message: str,
    *,
    recent_user_message: Optional[str] = None,
    conversation_id: Optional[uuid.UUID] = None,
    message_id: Optional[uuid.UUID] = None,
    mutated: Optional[List[UserMemory]] = None,
) -> MemoryCommandResult:
    """Runs the turn call and applies it. All writes are scoped to `user.id`."""
    active_memories, _ = await store.list_memories(
        session=session,
        user_id=user.id,
        status=MemoryStatus.ACTIVE.value,
        limit=CONTEXT_MEMORY_LIMIT,
        offset=0,
        with_total=False,
    )
    # Read once here: the turn call shows it to the model, and the result hands it to synthesis.
    style = await load_response_style(session, user.id)
    decision = await decide_turn(
        llm_gateway, session, user.id, user_message, active_memories, recent_user_message, style=style
    )
    if decision is None:
        return MemoryCommandResult(handled=False, response_style=style)

    owned_by_id: Dict[str, UserMemory] = {str(m.id): m for m in active_memories}
    result = MemoryCommandResult(
        handled=False,
        remaining_user_query=(decision.remaining_user_query or "").strip() or None,
        response_style=style,
    )

    # 1. Answer style.
    if not decision.style_update.is_empty():
        try:
            new_style = apply_style_update(style, decision.style_update)
            # Only a real change counts. The model often repeats the current style; that is
            # not an update and must not produce a "memory updated" card or confirmation.
            if new_style != style:
                await save_response_style(session, user.id, new_style)
                result.response_style = new_style
                result.handled = True
                result.actions_performed.append("STYLE")
                result.updated.append({
                    "memory_id": "response_style",
                    "text": describe_change(style, new_style),
                    "category": "answer style",
                })
        except Exception as exc:
            logger.error("Saving answer style failed for user %s: %s", user.id, exc, exc_info=True)
            result.handled = True
            result.failed.append("Could not save your answer style due to a storage error.")

    # 2. Explicit commands.
    already: List[str] = []
    for op in decision.operations:
        if op.op == MemoryOpType.NONE:
            already.extend(owned_by_id[i].content for i in op.target_memory_ids if i in owned_by_id)
            continue
        result.handled = True
        try:
            await execute_operation(
                store=store,
                session=session,
                client=client,
                user=user,
                op=op,
                owned_by_id=owned_by_id,
                conversation_id=conversation_id,
                message_id=message_id,
                result=result,
            )
        except Exception as exc:
            logger.error("Memory operation %s failed for user %s: %s", op.op.value, user.id, exc, exc_info=True)
            result.failed.append(f"Could not complete memory {op.op.value.lower()} due to a storage error.")
    if already:
        result.handled = True
        result.already_existed.extend(dict.fromkeys(already))

    # 3. Facts mentioned in passing. These are silent: they never make the turn "handled".
    for fact in decision.facts:
        saved = await _apply_fact(store, session, client, user.id, fact, owned_by_id, conversation_id, message_id)
        if saved is not None and mutated is not None:
            mutated.append(saved)

    if result.handled:
        result.factual_summary = build_factual_summary(result)
    return result


async def _apply_fact(
    store: MemoryStore,
    session: AsyncSession,
    client: Optional[QdrantClient],
    user_id: uuid.UUID,
    fact: ReconcileAction,
    owned_by_id: Dict[str, UserMemory],
    conversation_id: Optional[uuid.UUID],
    message_id: Optional[uuid.UUID],
) -> Optional[UserMemory]:
    if fact.action == ReconcileActionType.NOOP:
        return None
    validation = validate_memory_content((fact.content or "").strip(), is_explicit=False)
    if not validation.allowed:
        logger.info("Fact skipped by privacy guard for user %s: %s", user_id, validation.rejection_reason)
        return None
    category = normalize_memory_category(fact.category)
    target = owned_by_id.get(fact.target_memory_id or "")
    try:
        if fact.action == ReconcileActionType.SUPERSEDE and target is not None:
            pair = await store.supersede_memory(
                session=session,
                client=client,
                user_id=user_id,
                old_memory_id=target.id,
                new_content=validation.sanitized_content,
                category=category,
                source_type=MemorySourceType.AUTO_EXTRACTED.value,
                confidence=fact.confidence,
                source_conversation_id=conversation_id,
                source_message_id=message_id,
            )
            if pair:
                owned_by_id.pop(str(pair[0].id), None)
                owned_by_id[str(pair[1].id)] = pair[1]
                return pair[1]
            return None
        if fact.action == ReconcileActionType.UPDATE and target is not None:
            updated = await store.update_memory(
                session=session,
                client=client,
                user_id=user_id,
                memory_id=target.id,
                new_content=validation.sanitized_content,
                category=category,
            )
            return updated
        if any(m.content.strip().lower() == validation.sanitized_content.strip().lower() for m in owned_by_id.values()):
            return None
        created = await store.create_memory(
            session=session,
            client=client,
            user_id=user_id,
            content=validation.sanitized_content,
            category=category,
            source_type=MemorySourceType.AUTO_EXTRACTED.value,
            confidence=fact.confidence,
            source_conversation_id=conversation_id,
            source_message_id=message_id,
        )
        owned_by_id[str(created.id)] = created
        return created
    except Exception as exc:
        logger.warning("Saving fact (%s) failed for user %s: %s", fact.action.value, user_id, exc)
        return None
