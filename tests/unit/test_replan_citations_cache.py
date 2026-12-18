"""The replan gate, evidence dedupe, the chunk floor, citation repair, cache keys, router checks."""
from types import SimpleNamespace
from unittest.mock import patch

from backend.models.chat import ChatMessage, ChatRole, ExecutionPlan, PlanTask, PlanTaskType
from backend.services.executors.base import EvidenceBook
from backend.services.orchestration import orchestrator as orch
from backend.services.orchestration.turn_trace import TurnTrace
from backend.services.retrieval.citation_verifier import (
    reattribute_citations,
    remove_unsupported_citations,
    verify_citations,
)
from backend.services.retrieval.reranker_service import ConfidenceLevel, rerank_chunks
from backend.services.retrieval.retrieval_service import SearchResult
from backend.services.retrieval.semantic_cache import _entry_id, _normalize



# ---- replan gate -----------------------------------------------------------------------------

def _rag(task_id: int, level: ConfidenceLevel) -> tuple[PlanTask, SearchResult]:
    return (PlanTask(id=task_id, type=PlanTaskType.INTERNAL_RAG, query="q"),
            SearchResult(query="q", confidence=level, chunks=[]))


def test_replan_skipped_when_every_document_part_is_high():
    t1, r1 = _rag(1, ConfidenceLevel.HIGH)
    needed, why = orch._needs_replan([t1], {1: r1})
    assert not needed and "HIGH" in why


def test_replan_asked_when_a_part_is_weak_or_a_connector_ran():
    t1, r1 = _rag(1, ConfidenceLevel.HIGH)
    t2, r2 = _rag(2, ConfidenceLevel.FUZZY)
    assert orch._needs_replan([t1, t2], {1: r1, 2: r2})[0]
    web = PlanTask(id=3, type=PlanTaskType.EXTERNAL_WEB, query="q")
    assert orch._needs_replan([t1, web], {1: r1, 3: []})[0]


def test_router_query_that_copies_the_last_answer_is_replaced():
    answer = ("With 96.5% availability, the outage falls below 97.0%, so a 20% service credit of the "
              "affected month's recurring subscription fee applies if requested within 30 days.")
    history = [ChatMessage(role=ChatRole.USER, content="q"), ChatMessage(role=ChatRole.ASSISTANT, content=answer)]
    plan = ExecutionPlan(original_query="x", tasks=[PlanTask(id=1, type=PlanTaskType.INTERNAL_RAG, query=answer[:150])])
    user_text = "availability is 96.5% what service credit applies"
    orch._keep_query_off_last_answer(plan, history, user_text, TurnTrace())
    assert plan.tasks[0].query == user_text


# ---- evidence and rerank ---------------------------------------------------------------------

def test_evidence_book_numbers_a_repeated_chunk_once():
    book = EvidenceBook()
    a = book.add(citation="[Doc, Section: A]", text="t", chunk_id="c1", score=0.5)
    b = book.add(citation="[Doc, Section: A]", text="t", chunk_id="c1", score=0.9)
    assert a == b == 1 and len(book.citation_map) == 1 and book.evidence_chunks[0]["score"] == 0.9


def test_rerank_drops_chunks_under_the_fuzzy_floor_but_keeps_the_best():
    class FakeEncoder:
        def rerank(self, query, passages, batch_size=4):
            return [5.0, -4.0, 1.0, -6.0]  # sigmoid: 0.99, 0.018, 0.73, 0.002

    cands = [{"id": str(i), "text": f"p{i}"} for i in range(4)]
    with patch("backend.services.retrieval.reranker_service.get_reranker", return_value=FakeEncoder()):
        out = rerank_chunks("q", cands, top_k=5)
    assert [c.chunk_id for c in out] == ["0", "2"]

    class AllLow:
        def rerank(self, query, passages, batch_size=4):
            return [-3.0, -5.0]

    with patch("backend.services.retrieval.reranker_service.get_reranker", return_value=AllLow()):
        out = rerank_chunks("q", cands[:2], top_k=5)
    assert [c.chunk_id for c in out] == ["0"]  # the top score is still reported


# ---- citations -------------------------------------------------------------------------------

def test_bullet_first_word_is_not_treated_as_an_entity():
    chunks = [{"anchor": 1, "text": "API keys must be rotated every 90 days with an assigned owner.",
               "citation": "[northstar, Section: NCS-07]"}]
    result = verify_citations("- General API keys must be rotated every **90 days**[1].", chunks)
    assert result.is_faithful


def test_numbers_from_the_section_title_count_as_grounded():
    chunks = [{"anchor": 1, "text": "Static pool keys follow a 60-day rotation cadence.",
               "citation": "[Platform Manual 2026, Section: 20.1 Dynamic Secrets]", "section": "20.1 Dynamic Secrets"}]
    result = verify_citations("Key rotation is covered in the Platform Manual 2026 (Section 20.1)[1].", chunks)
    assert result.is_faithful


def test_wrong_marker_moves_to_the_supporting_chunk():
    chunks = [
        {"anchor": 1, "text": "Static pool keys follow a 60-day rotation cadence.", "citation": "[Platform]"},
        {"anchor": 2, "text": "API keys must be rotated every 90 days.", "citation": "[northstar]"},
    ]
    answer = "API keys must be rotated every 90 days[1]."
    first = verify_citations(answer, chunks)
    assert first.unsupported_anchors[0]["better_anchor"] == 2
    fixed, moved = reattribute_citations(answer, first.unsupported_anchors)
    assert moved == 1 and fixed == "API keys must be rotated every 90 days[2]."
    assert verify_citations(fixed, chunks).is_faithful


def test_unsupported_marker_without_a_better_chunk_is_removed():
    chunks = [{"anchor": 1, "text": "Static pool keys follow a 60-day rotation cadence.", "citation": "[Platform]"}]
    answer = "Refunds take 45 days[1]."
    res = verify_citations(answer, chunks)
    fixed, moved = reattribute_citations(answer, res.unsupported_anchors)
    assert moved == 0
    assert remove_unsupported_citations(fixed, res.unsupported_anchors) == "Refunds take 45 days."


# ---- cache key -------------------------------------------------------------------------------

def test_cache_key_ignores_case_spacing_and_punctuation():
    assert _normalize("  What service credit applies at 96.5% availability? ") == \
        _normalize("what service credit applies at 96.5% availability")
    assert _entry_id("admin", "How often?") == _entry_id("admin", "how often")
    assert _entry_id("admin", "how often") != _entry_id("HR|INTERNAL", "how often")


def test_trace_payload_survives_string_reasons():
    import json as _json
    trace = TurnTrace()
    trace.ok("rag.search", "search", top_score=0.9, queries=["q"])
    trace.ok("odd", "a string where a FailureReason belongs", reason="named")
    payload = trace.to_payload()
    _json.dumps(payload)
    assert payload["entries"][1]["reason"] == "named"


# ---- router check ----------------------------------------------------------------------------

def test_records_lookup_without_a_record_type_is_dropped():
    plan = ExecutionPlan(original_query="x", tasks=[
        PlanTask(id=1, type=PlanTaskType.EXTERNAL_WEB, query="q"),
        PlanTask(id=2, type=PlanTaskType.STRUCTURED_LOOKUP, query="sla"),
    ])
    orch._drop_empty_lookups(plan, "q", TurnTrace())
    assert [t.type for t in plan.tasks] == [PlanTaskType.EXTERNAL_WEB]
    only = ExecutionPlan(original_query="x", tasks=[PlanTask(id=1, type=PlanTaskType.STRUCTURED_LOOKUP, query="sla")])
    orch._drop_empty_lookups(only, "what is the sla", TurnTrace())
    assert [t.type for t in only.tasks] == [PlanTaskType.INTERNAL_RAG]
