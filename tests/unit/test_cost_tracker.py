import uuid
import pytest

from backend.db.database import async_session, init_db
from backend.services.orchestration.cost_tracker import (
    CostTracker,
    calculate_model_cost,
    get_model_pricing,
)


def test_calculate_model_cost():
    # Gemini 2.5 Flash has EXACT_PUBLISHED pricing ($0.10 prompt / $0.40 comp per 1M)
    cost, badge, note = calculate_model_cost("gemini/gemini-2.5-flash", "gemini", 1000, 500)
    assert badge == "EXACT_PUBLISHED"
    # prompt: (1000 / 1e6) * 0.10 = 0.00010
    # comp: (500 / 1e6) * 0.40 = 0.00020
    # total = 0.00030
    assert cost == 0.00030
    assert "Official Google AI Studio" in note

    # Groq qwen3.8-27b has ASSUMED_BENCHMARK pricing
    cost_groq, badge_groq, note_groq = calculate_model_cost("groq/qwen/qwen3.8-27b", "groq", 1000, 500)
    assert badge_groq == "ASSUMED_BENCHMARK"
    assert cost_groq == 0.00045
    assert "Groq free preview tier" in note_groq


@pytest.mark.asyncio
async def test_in_memory_cost_tracker_with_model_breakdown():
    tracker = CostTracker()
    test_user = uuid.uuid4()

    # Record 1 Groq call
    log1 = await tracker.record_usage(
        provider="groq",
        model="groq/qwen/qwen3.8-27b",
        prompt_tokens=2000,
        completion_tokens=1000,
        user_id=test_user,
        is_free_tier=True,
    )
    assert log1.prompt_tokens == 2000
    assert log1.completion_tokens == 1000
    assert log1.total_tokens == 3000
    assert log1.is_free_tier is True
    assert log1.cost_badge == "ASSUMED_BENCHMARK"
    assert log1.estimated_cost_usd > 0.0

    # Record 1 OpenRouter call for the same user
    log2 = await tracker.record_usage(
        provider="openrouter",
        model="openrouter/nvidia/nemotron-3.5-lightning:free",
        prompt_tokens=4000,
        completion_tokens=2000,
        user_id=test_user,
        is_free_tier=True,
    )
    assert log2.cost_badge == "ASSUMED_BENCHMARK"

    summary = await tracker.get_summary()
    assert summary["total_tokens"] == 9000
    assert summary["total_estimated_cost_usd"] > 0.0
    assert summary["actual_cash_spend_usd"] == 0.0
    assert summary["is_all_free_tier"] is True

    # Check provider bifurcation and nested model breakdown
    prov_b = summary["provider_breakdown"]
    assert "groq" in prov_b
    assert prov_b["groq"]["total_tokens"] == 3000
    assert "groq/qwen/qwen3.8-27b" in prov_b["groq"]["models"]
    m_info = prov_b["groq"]["models"]["groq/qwen/qwen3.8-27b"]
    assert m_info["cost_badge"] == "ASSUMED_BENCHMARK"
    assert m_info["total_tokens"] == 3000

    # Check user breakdown
    u_b = summary["user_breakdown"]
    assert str(test_user) in u_b
    assert u_b[str(test_user)]["total_tokens"] == 9000


@pytest.mark.asyncio
async def test_db_persistence_token_usage_with_badges():
    from sqlmodel import delete
    from backend.models.enums import ClearanceLevel, Role
    from backend.models.token_usage import TokenUsageLog
    from backend.models.user import User

    await init_db()

    tracker = CostTracker()
    test_uid = uuid.uuid4()
    test_user = User(
        id=test_uid,
        name="Cost Test User",
        username=f"cost_test_{test_uid.hex[:8]}",
        email=f"cost_test_{test_uid.hex[:8]}@cortex.test",
        job_title="QA Engineer",
        role=Role.EMPLOYEE,
        department="Engineering",
        clearance_level=ClearanceLevel.INTERNAL,
        hashed_password="x",
    )

    async with async_session() as session:
        session.add(test_user)
        await session.commit()
        try:
            log = await tracker.record_usage(
                provider="gemini",
                model="gemini/gemini-2.5-flash",
                prompt_tokens=5000,
                completion_tokens=1000,
                user_id=test_uid,
                is_free_tier=True,
                session=session,
            )
            assert log.cost_badge == "EXACT_PUBLISHED"

            # Query summary using DB aggregation
            summary = await tracker.get_summary(session=session)
            assert summary["total_tokens"] >= 6000
            assert "gemini" in summary["provider_breakdown"]
            gem_models = summary["provider_breakdown"]["gemini"]["models"]
            assert "gemini/gemini-2.5-flash" in gem_models
            assert gem_models["gemini/gemini-2.5-flash"]["cost_badge"] == "EXACT_PUBLISHED"
        finally:
            await session.execute(delete(TokenUsageLog).where(TokenUsageLog.user_id == test_uid))
            await session.execute(delete(User).where(User.id == test_uid))
            await session.commit()


async def _make_user() -> uuid.UUID:
    """token_usage.user_id references users, so the rows need a real user."""
    from backend.models.enums import ClearanceLevel, Role
    from backend.models.user import User

    uid = uuid.uuid4()
    async with async_session() as session:
        session.add(User(
            id=uid,
            name="Batch Writer User",
            username=f"batch_{uid.hex[:8]}",
            email=f"batch_{uid.hex[:8]}@cortex.test",
            job_title="QA Engineer",
            role=Role.EMPLOYEE,
            department="Engineering",
            clearance_level=ClearanceLevel.INTERNAL,
            hashed_password="hash",
        ))
        await session.commit()
    return uid


@pytest.mark.asyncio
async def test_batch_writer_commits_queued_rows_together_and_on_stop():
    """With the API's batch writer running, usage rows are queued and committed together; stopping
    the writer (app shutdown) commits whatever is still queued."""
    from sqlmodel import select

    from backend.models.token_usage import TokenUsageLog

    await init_db()
    tracker = CostTracker()
    tracker.USAGE_FLUSH_INTERVAL_S = 60.0  # no timed flush during the test
    user_id = await _make_user()
    tracker.start_batch_writer()
    try:
        for _ in range(3):
            await tracker.record_usage("groq", "llama-3.1-8b-instant", 10, 5, user_id=user_id)
        assert len(tracker._pending_rows) == 3
    finally:
        await tracker.stop_batch_writer()

    assert tracker._pending_rows == []
    async with async_session() as session:
        rows = (await session.execute(select(TokenUsageLog).where(TokenUsageLog.user_id == user_id))).scalars().all()
    assert len(rows) == 3


@pytest.mark.asyncio
async def test_without_batch_writer_each_row_is_written_at_once():
    from sqlmodel import select

    from backend.models.token_usage import TokenUsageLog

    await init_db()
    tracker = CostTracker()
    user_id = await _make_user()
    await tracker.record_usage("groq", "llama-3.1-8b-instant", 10, 5, user_id=user_id)
    assert tracker._pending_rows == []
    async with async_session() as session:
        rows = (await session.execute(select(TokenUsageLog).where(TokenUsageLog.user_id == user_id))).scalars().all()
    assert len(rows) == 1
