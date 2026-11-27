"""
Integration unit tests verifying long-term memory extraction, semantic search,
listing, and soft-deletion via canonical `memory_manager` and `memory_store`
(migrated from deprecated `episodic_memory_service` shim).
"""
import uuid
import pytest

from backend.db.database import async_session, init_db
from backend.db.qdrant import get_qdrant_client, init_user_memories_collection
from backend.models.enums import ClearanceLevel, Role
from backend.models.memory import MemoryStatus
from backend.models.user import User
from backend.services.memory.memory_manager import memory_manager
from backend.services.memory.memory_store import memory_store


@pytest.fixture(autouse=True)
async def setup_test_env():
    await init_db()
    client = get_qdrant_client()
    init_user_memories_collection(client)


@pytest.fixture
async def sample_user():
    async with async_session() as session:
        uid = uuid.uuid4().hex[:6]
        user = User(
            name=f"Ananya Sharma {uid}",
            username=f"ananya_{uid}",
            email=f"ananya_{uid}@cortex.local",
            job_title="Senior Platform Engineer",
            hashed_password="hash",
            role=Role.EMPLOYEE,
            department="Engineering",
            clearance_level=ClearanceLevel.INTERNAL,
            token_version=1,
            is_active=True,
        )
        session.add(user)
        await session.commit()
        await session.refresh(user)
        return user


@pytest.mark.asyncio
async def test_memory_manager_extraction_dedup_list_and_delete(sample_user):
    """
    Verifies personal user facts are extracted via `memory_manager`, searched,
    deduplicated against repeat facts, listed, and soft-deleted via `memory_store`.
    """
    client = get_qdrant_client()

    async with async_session() as session:
        msg1 = "Hi, my name is Ananya and I work primarily out of the Bangalore tech campus."
        mutated1 = await memory_manager.extract_and_reconcile(
            session=session,
            client=client,
            user_id=sample_user.id,
            user_message=msg1,
        )
        facts1 = [m.content for m in mutated1]
        assert len(facts1) >= 1
        assert any("Bangalore" in f or "campus" in f or "office" in f or "work" in f for f in facts1)

        hits = await memory_store.semantic_search(
            session=session,
            client=client,
            user_id=sample_user.id,
            query="Which office does the user work from?",
        )
        assert len(hits) >= 1
        assert any("Bangalore" in m.content for m, _score in hits)

        msg2 = "As I mentioned, I am based out of the Bangalore office."
        mutated2 = await memory_manager.extract_and_reconcile(
            session=session,
            client=client,
            user_id=sample_user.id,
            user_message=msg2,
        )
        assert len(mutated2) == 0

        all_memories, _total = await memory_store.list_memories(
            session=session,
            user_id=sample_user.id,
            status=MemoryStatus.ACTIVE.value,
        )
        assert len(all_memories) == len(facts1)

        deleted = await memory_store.soft_delete_memory(
            session=session,
            client=client,
            user_id=sample_user.id,
            memory_id=all_memories[0].id,
        )
        assert deleted is True

        post_delete, _ = await memory_store.list_memories(
            session=session,
            user_id=sample_user.id,
            status=MemoryStatus.ACTIVE.value,
        )
        assert len(post_delete) == len(all_memories) - 1
        assert not any(p.id == all_memories[0].id for p in post_delete)


@pytest.mark.asyncio
async def test_memory_manager_general_category(sample_user):
    """Verifies durable uncategorized facts persist under a valid memory category."""
    client = get_qdrant_client()
    msg = "Just an FYI, my official company mentor is Rajesh from the architecture guild."
    async with async_session() as session:
        mutated = await memory_manager.extract_and_reconcile(
            session=session,
            client=client,
            user_id=sample_user.id,
            user_message=msg,
        )
        assert len(mutated) >= 1

        stored, _ = await memory_store.list_memories(
            session=session,
            user_id=sample_user.id,
            status=MemoryStatus.ACTIVE.value,
        )
        mentor_facts = [m for m in stored if "Rajesh" in m.content or "mentor" in m.content.lower()]
        assert len(mentor_facts) >= 1
        assert mentor_facts[0].category in ["general", "project_context", "preference"]
