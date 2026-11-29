"""
Regression tests for Issue 6: Citation grounding verifier must enforce numbers and named
entities, tighten default overlap above 0.20, avoid metadata false positives, and eliminate
misleading 'entailment' terminology.

Tests must fail on pre-fix code and pass after Fix 6.
"""
from pathlib import Path

from backend.services.retrieval import citation_verifier
from backend.services.retrieval.citation_verifier import verify_citations


def test_wrong_number_surrounded_by_matching_words_fails():
    evidence = [
        {
            "anchor": 1,
            "citation": "[HR Remote Work Policy]",
            "section": "Internet",
            "text": "The remote work internet reimbursement monthly cap is Rs 1500 per month for full-time engineering employees.",
        }
    ]
    wrong_num_answer = (
        "The remote work internet reimbursement monthly cap is Rs 99999 per month for full-time engineering employees [1]."
    )
    res = verify_citations(wrong_num_answer, evidence)
    assert res.supported_count == 0
    assert res.is_faithful is False
    assert res.unsupported_anchors[0]["reason"] == "ungrounded_numeric_claim"


def test_wrong_named_entity_surrounded_by_matching_words_fails():
    evidence = [
        {
            "anchor": 1,
            "citation": "[Engineering Travel Policy]",
            "section": "Meals",
            "text": "Daily meal allowance is Rs 2,500 per day for traveling engineers in Bengaluru.",
        }
    ]
    wrong_city_answer = "Daily meal allowance is Rs 2,500 per day for traveling engineers in Mumbai [1]."
    res = verify_citations(wrong_city_answer, evidence)
    assert res.supported_count == 0
    assert res.is_faithful is False
    assert res.unsupported_anchors[0]["reason"] == "ungrounded_entity_claim"


def test_wrong_acronym_entity_fails():
    evidence = [
        {
            "anchor": 1,
            "citation": "[DPDP Compliance]",
            "section": "Breach",
            "text": "Breach notification must be submitted to DPBI within 72 hours under the DPDP Act.",
        }
    ]
    wrong_agency = "Breach notification must be submitted to CERT-In within 72 hours under the DPDP Act [1]."
    res = verify_citations(wrong_agency, evidence)
    assert res.supported_count == 0
    assert res.is_faithful is False


def test_header_version_metadata_does_not_satisfy_numeric_claim():
    evidence = [
        {
            "anchor": 1,
            "citation": "[Travel Policy (2026)]",
            "section": "Meals",
            "stamped_content": "[Document: Travel Policy | Version: 1 | Department: Engineering | Section: Meals]\n\nMeal cap is Rs 2,500 per day.",
            "text": "Meal cap is Rs 2,500 per day.",
        }
    ]
    bad_claim = "Meal cap covers 1 free dinner and 2026 flight perks [1]."
    res = verify_citations(bad_claim, evidence)
    assert res.supported_count == 0
    assert res.is_faithful is False


def test_grounded_claim_with_comma_normalized_number_and_entities_passes():
    evidence = [
        {
            "anchor": 1,
            "citation": "[Engineering Travel Policy]",
            "section": "Travel",
            "text": "Engineering employees traveling to Bengaluru receive Rs 2,500 per day via Uber for Business.",
        }
    ]
    grounded = "Traveling engineers in Bengaluru get Rs 2500 daily via Uber for Business [1]."
    res = verify_citations(grounded, evidence)
    assert res.supported_count == 1
    assert res.is_faithful is True


def test_citation_verifier_and_chat_service_never_use_entailment_name():
    root = Path(__file__).resolve().parent.parent.parent
    verifier_src = (root / "backend" / "services" / "retrieval" / "citation_verifier.py").read_text(encoding="utf-8")
    chat_src = (root / "backend" / "services" / "orchestration" / "chat_service.py").read_text(encoding="utf-8")
    assert "entailment" not in verifier_src.lower()
    assert "entailment" not in chat_src.lower()
    assert not hasattr(citation_verifier, "_tokenize_for_entailment")
