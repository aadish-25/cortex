from typing import List, Optional
import logging
import uuid

from qdrant_client import QdrantClient
from sqlalchemy.ext.asyncio import AsyncSession

from backend.models.memory import UserMemory
from backend.models.user import User
from backend.db.database import async_session
from backend.services.memory.manager.turn import process_turn
from backend.services.memory.manager.retriever import retrieve_relevant_user_memories
from backend.services.memory.manager.types import (
    EXACT_DUPLICATE_THRESHOLD,
    MEMORY_RETRIEVAL_THRESHOLD,
    MemoryCommandResult,
)
from backend.services.memory.memory_store import MemoryStore, memory_store
from backend.services.orchestration.llm_service import llm_service

logger = logging.getLogger(__name__)


class MemoryManagerService:
    """
    Memory facade for Cortex. Callers keep these three entry points:
      - handle_explicit_command: the one structured memory call for a turn (`manager/turn.py`)
        covering commands, facts in passing and answer style
      - retrieve_relevant_memories: no-LLM retrieval with one similarity threshold (`manager/retriever.py`)
      - extract_and_reconcile_background: the same turn call on its own DB session
    """

    def __init__(self, store: Optional[MemoryStore] = None) -> None:
        self.store = store or memory_store

    async def handle_explicit_command(
        self,
        session: AsyncSession,
        client: Optional[QdrantClient],
        user: User,
        user_message: str,
        *,
        recent_user_message: Optional[str] = None,
        conversation_id: Optional[uuid.UUID] = None,
        message_id: Optional[uuid.UUID] = None,
        bypass_gate: bool = False,
    ) -> MemoryCommandResult:
        # `bypass_gate` is kept for callers; there is no gate any more.
        return await process_turn(
            store=self.store,
            llm_gateway=llm_service,
            session=session,
            client=client,
            user=user,
            user_message=user_message,
            recent_user_message=recent_user_message,
            conversation_id=conversation_id,
            message_id=message_id,
        )

    async def retrieve_relevant_memories(
        self,
        session: AsyncSession,
        client: Optional[QdrantClient],
        user: User,
        query: str,
        *,
        max_preferences: int = 8,
        max_semantic: int = 5,
    ) -> List[str]:
        return await retrieve_relevant_user_memories(
            store=self.store,
            session=session,
            client=client,
            user=user,
            query=query,
            max_preferences=max_preferences,
            max_semantic=max_semantic,
        )

    async def extract_and_reconcile(
        self,
        session: AsyncSession,
        client: Optional[QdrantClient],
        user_id: uuid.UUID,
        user_message: str,
        *,
        recent_user_message: Optional[str] = None,
        conversation_id: Optional[uuid.UUID] = None,
        message_id: Optional[uuid.UUID] = None,
    ) -> List[UserMemory]:
        user = await session.get(User, user_id)
        if user is None:
            return []
        mutated: List[UserMemory] = []
        await process_turn(
            store=self.store,
            llm_gateway=llm_service,
            session=session,
            client=client,
            user=user,
            user_message=user_message,
            recent_user_message=recent_user_message,
            conversation_id=conversation_id,
            message_id=message_id,
            mutated=mutated,
        )
        return mutated

    async def extract_and_reconcile_background(
        self,
        client: Optional[QdrantClient],
        user_id: uuid.UUID,
        user_message: str,
        *,
        recent_user_message: Optional[str] = None,
        conversation_id: Optional[uuid.UUID] = None,
        message_id: Optional[uuid.UUID] = None,
    ) -> None:
        try:
            async with async_session() as bg_session:
                await self.extract_and_reconcile(
                    bg_session,
                    client,
                    user_id,
                    user_message,
                    recent_user_message=recent_user_message,
                    conversation_id=conversation_id,
                    message_id=message_id,
                )
        except Exception as exc:
            logger.warning("Background memory turn failed safely: %s", exc)


memory_manager = MemoryManagerService()

__all__ = [
    "EXACT_DUPLICATE_THRESHOLD",
    "MEMORY_RETRIEVAL_THRESHOLD",
    "MemoryCommandResult",
    "MemoryManagerService",
    "memory_manager",
]
