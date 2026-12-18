"""Document scope, the replan gate, evidence dedupe, the chunk floor and citation repair."""
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

from backend.models.chat import ChatMessage, ChatRole, ExecutionPlan, PlanTask, PlanTaskType
from backend.models.enums import ClearanceLevel, Role
from backend.services.executors.base import EvidenceBook
from backend.services.orchestration import orchestrator as orch
from backend.services.orchestration.turn_trace import TurnTrace
from backend.services.retrieval import doc_scope as ds
from backend.services.retrieval.citation_verifier import (
    reattribute_citations,
    remove_unsupported_citations,
    verify_citations,
)
from backend.services.retrieval.reranker_service import ConfidenceLevel, rerank_chunks
from backend.services.retrieval.retrieval_service import SearchResult
from backend.services.retrieval.semantic_cache import _entry_id, _normalize

ADMIN = SimpleNamespace(role=Role.ADMIN, department="Enterprise", clearance_level=ClearanceLevel.CONFIDENTIAL)
HR_USER = SimpleNamespace(role=Role.EMPLOYEE, department="HR", clearance_level=ClearanceLevel.INTERNAL)


def _catalogue() -> ds.Catalogue:
    docs = {
        "ns": ds.DocInfo("ns", "northstar cloud source handbook", "Enterprise", "Public"),
        "pl": ds.DocInfo("pl", "Platform Architecture Manual 2026", "Engineering", "Confidential"),
        "mp": ds.DocInfo("mp", "Meridian Pay - Pricing", "Enterprise", "Public"),
        "md": ds.DocInfo("md", "Project Meridian - Playbook", "Enterprise", "Public"),
    }
    return ds.Catalogue(docs=docs, names={"northstar": {"ns"}, "meridian": {"mp", "md"}})


# ---- names -----------------------------------------------------------------------------------

def test_is_name_rules():
    # only the titled document uses it
    assert ds._is_name("northstar", {"a"}, Counter({"a": 2}), 2, 2)
    # used everywhere, rarely capitalised: not a name
    assert not ds._is_name("security", {"a"}, Counter({d: 10 for d in "abcdefghij"}), 30, 100)
    # a capitalised project name mentioned across the corpus is still a name
    assert ds._is_name("apex", {"a"}, Counter({"a": 50, **{d: 5 for d in "bcdefghijk"}}), 96, 100)
    # titles three documents: too broad
    assert not ds._is_name("project", {"a", "b", "c"}, Counter({"a": 1}), 1, 1)


def test_named_documents_is_typo_tolerant_and_respects_access():
    cat = _catalogue()
    assert ds.named_documents("northstart api key rotatiioin", cat, ADMIN) == {"ns"}
    assert ds.named_documents("north star plans", cat, ADMIN) == {"ns"}
    assert ds.named_documents("meridian pricing", cat, ADMIN) == {"mp", "md"}
    assert ds.named_documents("how often must api keys be rotated", cat, ADMIN) == set()


def test_scope_named_now_then_sticky_then_cleared():
    cat = _catalogue()
    history = [
        ChatMessage(role=ChatRole.USER, content="i want northstar api key rotation information"),
        ChatMessage(role=ChatRole.ASSISTANT, content="90 days [1]"),
        ChatMessage(role=ChatRole.USER, content="what is northstar"),
        ChatMessage(role=ChatRole.ASSISTANT, content="A SaaS platform [1]"),
    ]
    with patch.object(ds, "get_catalogue", return_value=cat):
        now = ds.resolve_scope(None, ADMIN, "meridian pricing", history)
        assert now.doc_ids == ["md", "mp"] or set(now.doc_ids) == {"md", "mp"}
        assert now.reason == "named"

        sticky = ds.resolve_scope(None, ADMIN, "how often must api keys eb roataed", history)
        assert sticky.doc_ids == ["ns"] and sticky.reason == "earlier_turn"

        assert ds.resolve_scope(None, ADMIN, "check all documents for key rotation", history) is None

        ref = ds.resolve_scope(None, ADMIN, "are these from different pages", [], referenced_doc_ids=["pl"])
        assert ref.doc_ids == ["pl"] and ref.reason == "referenced_answer"


def test_scope_never_names_a_document_the_user_cannot_read():
    cat = _catalogue()
    cat.names["platform"] = {"pl"}
    assert ds.named_documents("platform manual", cat, HR_USER) == set()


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

def test_cache_key_ignores_case_spacing_and_punctuation_but_not_scope():
    assert _normalize("  What service credit applies at 96.5% availability? ") == \
        _normalize("what service credit applies at 96.5% availability")
    assert _entry_id("admin", "", "How often?") == _entry_id("admin", "", "how often")
    assert _entry_id("admin", "ns", "how often") != _entry_id("admin", "", "how often")


def test_trace_payload_survives_scope_details_and_string_reasons():
    import json as _json
    trace = TurnTrace()
    trace.ok("scope", "1 document(s) in scope", basis="named", documents=["northstar"])
    trace.ok("odd", "a string where a FailureReason belongs", reason="named")
    payload = trace.to_payload()
    _json.dumps(payload)
    assert payload["entries"][1]["reason"] == "named"


# ---- router check ----------------------------------------------------------------------------
import pytest as _pytest


@_pytest.mark.asyncio
async def test_question_naming_documents_is_searched_in_the_documents_not_the_web():
    cat = _catalogue()
    plan = ExecutionPlan(original_query="x", tasks=[
        PlanTask(id=1, type=PlanTaskType.EXTERNAL_WEB, query="compare northstar availability"),
        PlanTask(id=2, type=PlanTaskType.STRUCTURED_LOOKUP, query="sla"),
    ])
    with patch.object(orch, "get_catalogue", return_value=cat):
        await orch._keep_named_documents_in_the_documents(None, ADMIN, plan, "Compare northstar availability SLAs", TurnTrace())
    assert [t.type for t in plan.tasks] == [PlanTaskType.INTERNAL_RAG]


@_pytest.mark.asyncio
async def test_web_stays_when_the_user_asks_for_it_or_names_no_document():
    cat = _catalogue()
    asked = ExecutionPlan(original_query="x", tasks=[PlanTask(id=1, type=PlanTaskType.EXTERNAL_WEB, query="q")])
    public = ExecutionPlan(original_query="x", tasks=[PlanTask(id=1, type=PlanTaskType.EXTERNAL_WEB, query="q")])
    with patch.object(orch, "get_catalogue", return_value=cat):
        await orch._keep_named_documents_in_the_documents(None, ADMIN, asked, "search the web for northstar news", TurnTrace())
        await orch._keep_named_documents_in_the_documents(None, ADMIN, public, "best laptops under 50000", TurnTrace())
    assert [t.type for t in asked.tasks] == [PlanTaskType.INTERNAL_RAG, PlanTaskType.EXTERNAL_WEB]
    assert [t.type for t in public.tasks] == [PlanTaskType.EXTERNAL_WEB]
