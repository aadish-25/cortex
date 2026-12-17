import uuid
import pytest
from backend.db.database import async_session, init_db
from backend.models.chat import ChatRole
from backend.models.enums import ClearanceLevel, Role
from backend.models.user import User
from backend.services.orchestration.memory_service import (
    MAX_CONVERSATION_TOKENS,
    estimate_token_count,
    memory_service,
)


@pytest.fixture(autouse=True)
async def setup_database():
    await init_db()


@pytest.fixture
async def sample_user():
    async with async_session() as session:
        uid = uuid.uuid4().hex[:6]
        user = User(
            name=f"Rohan Verma {uid}",
            username=f"rohan_{uid}",
            email=f"rohan_{uid}@cortex.local",
            job_title="Lead DevOps Engineer",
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
async def test_get_or_create_conversation(sample_user):
    """Verifies provisioning a new conversation and retrieving an existing one."""
    async with async_session() as session:
        # Create brand new conversation
        conv1 = await memory_service.get_or_create_conversation(session, sample_user.id)
        assert conv1.id is not None
        assert conv1.user_id == sample_user.id
        assert conv1.title == "New Conversation"

        # Retrieve the exact same conversation
        conv_retrieved = await memory_service.get_or_create_conversation(
            session, sample_user.id, conversation_id=conv1.id
        )
        assert conv_retrieved.id == conv1.id


@pytest.mark.asyncio
async def test_append_message_and_retrieve_history(sample_user):
    """Verifies persisting user and assistant messages with citation JSON."""
    async with async_session() as session:
        conv = await memory_service.get_or_create_conversation(session, sample_user.id)

        # 1. User message
        m1 = await memory_service.append_message(
            session=session,
            conversation_id=conv.id,
            sender="user",
            content="What is the meal allowance for travel?",
        )
        assert m1.sender == "user"
        assert m1.citations is None

        # 2. Assistant message with citations
        cites = ["[Travel Policy, Section: Meal Allowance, p. 2]"]
        m2 = await memory_service.append_message(
            session=session,
            conversation_id=conv.id,
            sender="assistant",
            content="The standard meal allowance is ₹2,500 per day.",
            citations=cites,
        )
        assert m2.sender == "assistant"
        assert cites[0] in m2.citations

        # 3. Retrieve history
        history = await memory_service.get_conversation_history(session, conv.id)
        assert len(history) == 2
        assert history[0].role == ChatRole.USER
        assert history[0].content == "What is the meal allowance for travel?"
        assert history[1].role == ChatRole.ASSISTANT
        assert "₹2,500" in history[1].content


def test_build_user_context_block(sample_user):
    """Verifies that authenticated employee facts are injected into context."""
    block = memory_service.build_user_context_block(sample_user)
    assert sample_user.name in block
    assert sample_user.email not in block
    assert "Engineering" in block
    assert "Employee" in block
    assert "Internal" in block


def test_estimate_token_count():
    """Verifies fast character-based token estimation."""
    text = "Hello world! This is a test prompt for token estimation."
    tokens = estimate_token_count(text)
    assert 10 <= tokens <= 20
    assert estimate_token_count("") == 0


@pytest.mark.asyncio
async def test_prepare_context_window_short_history(sample_user):
    """Verifies that short conversations remain intact without summarization."""
    async with async_session() as session:
        conv = await memory_service.get_or_create_conversation(session, sample_user.id)
        await memory_service.append_message(session, conv.id, "user", "Hello")
        await memory_service.append_message(session, conv.id, "assistant", "Hi! How can I help?")

        window, is_near_ceiling = await memory_service.prepare_context_window(
            session, conv.id, sample_user
        )
        assert len(window) == 2
        assert is_near_ceiling is False
        assert window[0].content == "Hello"
        assert window[1].content == "Hi! How can I help?"


@pytest.mark.asyncio
async def test_auto_title_conversation(sample_user):
    """Verifies auto-generating a concise 3-5 word title on Turn 1."""
    async with async_session() as session:
        conv = await memory_service.get_or_create_conversation(session, sample_user.id)
        assert conv.title == "New Conversation"

        await memory_service.auto_title_conversation_if_needed(
            session=session,
            conversation=conv,
            first_user_prompt="How do I configure PostgreSQL connection pool settings for Kubernetes staging?",
        )
        assert conv.title != "New Conversation"
        assert len(conv.title) > 0


@pytest.mark.asyncio
async def test_lazy_cached_summary_compaction(sample_user, monkeypatch):
    """
    Verifies that when a cached summary exists on Conversation,
    it is prepended to recent turns without invoking the LLM summarizer on every turn.
    Also verifies DB messages are 100% preserved.
    """
    summarize_called = False

    async def mock_generate_text(*args, **kwargs):
        nonlocal summarize_called
        summarize_called = True
        return "Executive brief: Kubernetes staging configuration."

    monkeypatch.setattr(
        "backend.services.orchestration.memory_service.llm_service.generate_text",
        mock_generate_text,
    )

    async with async_session() as session:
        conv = await memory_service.get_or_create_conversation(session, sample_user.id)
        # Pre-set cached summary
        conv.summary = "Cached executive brief: User discussed Kubernetes staging clusters."
        session.add(conv)
        await session.commit()

        # Add 6 messages to conversation
        for i in range(6):
            sender = "user" if i % 2 == 0 else "assistant"
            await memory_service.append_message(session, conv.id, sender, f"Turn {i} content")

        # Call prepare_context_window
        window, is_near = await memory_service.prepare_context_window(session, conv.id, sample_user)

        # Should NOT have called LLM summarizer because cached summary was reused!
        assert summarize_called is False

        # Window should have the executive summary + the recent turns
        assert len(window) == 5  # 1 summary message + 4 recent turns
        assert "[Executive Context Summary of Past Turns]" in window[0].content
        assert "Cached executive brief" in window[0].content
        assert window[-1].content == "Turn 5 content"

        # Assert DB retains all 6 messages verbatim
        db_history = await memory_service.get_conversation_history(session, conv.id)
        assert len(db_history) == 6


@pytest.mark.asyncio
async def test_branch_ancestry_isolation(sample_user):
    """Verifies that branch traversal excludes turns from sibling assistant/user branches."""
    async with async_session() as session:
        conv = await memory_service.get_or_create_conversation(session, sample_user.id)
        u1 = await memory_service.append_message(session, conv.id, "user", "Prompt A")
        a1 = await memory_service.append_message(session, conv.id, "assistant", "Answer A1", parent_message_id=u1.id, variant_index=1)
        a2 = await memory_service.append_message(session, conv.id, "assistant", "Answer A2", parent_message_id=u1.id, variant_index=2)
        u2 = await memory_service.append_message(session, conv.id, "user", "Prompt B on A1", parent_message_id=a1.id)
        b1 = await memory_service.append_message(session, conv.id, "assistant", "Answer B1", parent_message_id=u2.id, variant_index=1)

        branch_a2 = await memory_service.get_conversation_history(session, conv.id, leaf_message_id=a2.id)
        assert [m.content for m in branch_a2] == ["Prompt A", "Answer A2"]

        branch_b1 = await memory_service.get_conversation_history(session, conv.id, leaf_message_id=b1.id)
        assert [m.content for m in branch_b1] == ["Prompt A", "Answer A1", "Prompt B on A1", "Answer B1"]

        root_edit = await memory_service.get_conversation_history(session, conv.id, empty_branch=True)
        assert root_edit == []



# --- Branch history read (recursive query from the leaf) -------------------------------------

async def _add_messages(session, conv_id, specs):
    """specs: (key, sender, content, parent_key, variant_index). Created 1 s apart, in order."""
    from datetime import datetime, timedelta, timezone
    from backend.models.chat import Message

    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    ids = {}
    for i, (key, sender, content, parent_key, variant) in enumerate(specs):
        ids[key] = uuid.uuid4()
        session.add(Message(
            id=ids[key],
            conversation_id=conv_id,
            sender=sender,
            content=content,
            parent_message_id=ids[parent_key] if parent_key else None,
            variant_index=variant,
            created_at=t0 + timedelta(seconds=i),
        ))
    await session.commit()
    return ids


@pytest.mark.asyncio
async def test_branch_history_follows_parent_links_and_skips_siblings(sample_user):
    async with async_session() as session:
        conv = await memory_service.get_or_create_conversation(session, sample_user.id)
        ids = await _add_messages(session, conv.id, [
            ("u1", "user", "Q1", None, 1),
            ("a1", "assistant", "A1", "u1", 1),
            ("u2", "user", "Q2", "a1", 1),
            ("a2", "assistant", "A2", "u2", 1),
            ("a2b", "assistant", "A2 regenerated", "u2", 2),
            ("u2e", "user", "Q2 edited", "a1", 2),
            ("a2e", "assistant", "A2 on edit", "u2e", 1),
        ])

        main = await memory_service.get_conversation_history(session, conv.id, limit=200, leaf_message_id=ids["a2"])
        assert [m.content for m in main] == ["Q1", "A1", "Q2", "A2"]

        regen = await memory_service.get_conversation_history(session, conv.id, limit=200, leaf_message_id=ids["a2b"])
        assert [m.content for m in regen] == ["Q1", "A1", "Q2", "A2 regenerated"]

        edited = await memory_service.get_conversation_history(session, conv.id, limit=200, leaf_message_id=ids["a2e"])
        assert [m.content for m in edited] == ["Q1", "A1", "Q2 edited", "A2 on edit"]


@pytest.mark.asyncio
async def test_branch_history_limit_keeps_the_newest_turns(sample_user):
    async with async_session() as session:
        conv = await memory_service.get_or_create_conversation(session, sample_user.id)
        ids = await _add_messages(session, conv.id, [
            ("u1", "user", "Q1", None, 1),
            ("a1", "assistant", "A1", "u1", 1),
            ("u2", "user", "Q2", "a1", 1),
            ("a2", "assistant", "A2", "u2", 1),
        ])
        tail = await memory_service.get_conversation_history(session, conv.id, limit=3, leaf_message_id=ids["a2"])
        assert [m.content for m in tail] == ["A1", "Q2", "A2"]


@pytest.mark.asyncio
async def test_branch_history_links_legacy_unlinked_user_turn(sample_user):
    """A user turn saved before parent links existed is joined to the closest earlier reply."""
    async with async_session() as session:
        conv = await memory_service.get_or_create_conversation(session, sample_user.id)
        ids = await _add_messages(session, conv.id, [
            ("u1", "user", "Q1", None, 1),
            ("a1", "assistant", "A1", "u1", 1),
            ("u2", "user", "Q2 legacy", None, 1),
            ("a2", "assistant", "A2", "u2", 1),
        ])
        history = await memory_service.get_conversation_history(session, conv.id, limit=200, leaf_message_id=ids["a2"])
        assert [m.content for m in history] == ["Q1", "A1", "Q2 legacy", "A2"]


@pytest.mark.asyncio
async def test_branch_history_unknown_or_foreign_leaf_is_empty(sample_user):
    async with async_session() as session:
        conv = await memory_service.get_or_create_conversation(session, sample_user.id)
        other = await memory_service.get_or_create_conversation(session, sample_user.id)
        ids = await _add_messages(session, other.id, [("u1", "user", "Elsewhere", None, 1)])
        assert await memory_service.get_conversation_history(session, conv.id, leaf_message_id=uuid.uuid4()) == []
        assert await memory_service.get_conversation_history(session, conv.id, leaf_message_id=ids["u1"]) == []


@pytest.mark.asyncio
async def test_branch_history_carries_route_and_evidence_not_citations(sample_user):
    import json as _json

    async with async_session() as session:
        conv = await memory_service.get_or_create_conversation(session, sample_user.id)
        u1 = await memory_service.append_message(session, conv.id, "user", "Q1")
        a1 = await memory_service.append_message(
            session, conv.id, "assistant", "A1", parent_message_id=u1.id,
            citations={"citations": ["Doc p1"]}, route="INTERNAL_RAG", evidence={"query": "q"},
        )
        history = await memory_service.get_conversation_history(session, conv.id, leaf_message_id=a1.id)
        assert history[-1].route == "INTERNAL_RAG"
        assert history[-1].evidence == {"query": "q"}
        assert _json.dumps({"citations": ["Doc p1"]}) not in str(history[-1].model_dump())


@pytest.mark.asyncio
async def test_branch_history_read_is_a_fixed_number_of_statements(sample_user):
    """The read no longer grows with the conversation: one recursive query (plus, when the branch
    starts at a parentless user turn, one indexed existence check)."""
    from backend.db.query_counter import start_counting

    async with async_session() as session:
        conv = await memory_service.get_or_create_conversation(session, sample_user.id)
        specs = [("u0", "user", "Q0", None, 1)]
        prev = "u0"
        for i in range(1, 30):
            key = f"m{i}"
            specs.append((key, "assistant" if i % 2 else "user", f"turn {i}", prev, 1))
            prev = key
        ids = await _add_messages(session, conv.id, specs)

        counter = start_counting()
        history = await memory_service.get_conversation_history(session, conv.id, limit=200, leaf_message_id=ids[prev])
        assert len(history) == 30
        assert counter.statements <= 2


@pytest.mark.asyncio
async def test_append_message_bumps_conversation_without_reading_it(sample_user):
    from backend.db.query_counter import start_counting
    from backend.models.chat import Conversation

    async with async_session() as session:
        conv = await memory_service.get_or_create_conversation(session, sample_user.id)
        counter = start_counting()
        msg = await memory_service.append_message(session, conv.id, "user", "hello")
        # INSERT + UPDATE, one commit, no SELECT of the conversation and no refresh
        assert counter.statements == 2
        assert counter.commits == 1

    async with async_session() as fresh:
        stored = await fresh.get(Conversation, conv.id)
        assert stored is not None
        stored_at = stored.updated_at.replace(tzinfo=None)
        assert stored_at == msg.created_at.replace(tzinfo=None)


@pytest.mark.asyncio
async def test_window_state_reuses_the_conversation_row_it_is_given(sample_user):
    from backend.db.query_counter import start_counting

    async with async_session() as session:
        conv = await memory_service.get_or_create_conversation(session, sample_user.id)
        u1 = await memory_service.append_message(session, conv.id, "user", "Q1")

        counter = start_counting()
        await memory_service.load_window_state(session, conv.id, leaf_message_id=u1.id, conversation=conv)
        with_row = counter.statements

        counter = start_counting()
        await memory_service.load_window_state(session, conv.id, leaf_message_id=u1.id)
        assert counter.statements == with_row + 1
