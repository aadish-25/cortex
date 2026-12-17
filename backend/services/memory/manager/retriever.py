import logging
from typing import List, Optional

from qdrant_client import QdrantClient
from sqlalchemy.ext.asyncio import AsyncSession

from backend.models.memory import MemoryCategory
from backend.models.user import User
from backend.services.memory.manager.types import MEMORY_RETRIEVAL_THRESHOLD
from backend.services.memory.store.repository import MemoryStore

logger = logging.getLogger(__name__)


async def retrieve_relevant_user_memories(
    store: MemoryStore,
    session: AsyncSession,
    client: Optional[QdrantClient],
    user: User,
    query: str,
    *,
    max_preferences: int = 8,
    max_semantic: int = 5,
) -> List[str]:
    """
    No-LLM retrieval with two separate budgets:
      1. Always load up to `max_preferences` active `preference` memories (Redis-cached).
      2. Stop if the user has no other active memories.
      3. Otherwise one Qdrant similarity search at MEMORY_RETRIEVAL_THRESHOLD for up to
         `max_semantic` non-preference memories. Preferences are excluded from the search because
         step 1 already loaded them; letting them in would repeat them and use up the search budget.
    The result holds at most max_preferences + max_semantic memories. No regex decides whether to search.
    """
    formatted: List[str] = []
    seen_texts: set[str] = set()

    try:
        prefs = await store.get_active_preferences(session=session, user_id=user.id, limit=max_preferences)
        for p in prefs[:max_preferences]:
            if p not in seen_texts:
                seen_texts.add(p)
                formatted.append(f"[preference] {p}")
    except Exception as exc:
        logger.warning("Failed to load user preferences (%s); continuing", exc)

    if not (query or "").strip():
        return formatted

    try:
        non_pref_count = await store.get_active_non_pref_count(session=session, user_id=user.id)
    except Exception as exc:
        logger.warning("Failed to count active user memories (%s); continuing", exc)
        return formatted

    if non_pref_count == 0:
        return formatted

    semantic_hits = await store.semantic_search(
        session=session,
        client=client,
        user_id=user.id,
        query=query,
        limit=max_semantic,
        threshold=MEMORY_RETRIEVAL_THRESHOLD,
        exclude_categories=[MemoryCategory.PREFERENCE.value],
    )
    added = 0
    for mem, _score in semantic_hits:
        if added >= max_semantic:
            break
        if mem.content not in seen_texts:
            seen_texts.add(mem.content)
            formatted.append(f"[{mem.category}] {mem.content}")
            added += 1

    return formatted
