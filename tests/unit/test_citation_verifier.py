"""
Unit tests for Citation Lexical & Factual Grounding Verifier (Task 15).
"""
from backend.services.retrieval.citation_verifier import (
    sanitize_out_of_range_citations,
    verify_citations,
)


class TestCitationVerifier:
    """Verifies [N] citation grounding checks and hallucinated anchor handling."""

    def test_grounded_citation_scores_perfect_faithfulness(self):
        evidence = [
            {
                "anchor": 1,
                "citation": "[Engineering Travel Policy, Section: Meal Allowance]",
                "section": "Meal Allowance",
                "text": "Traveling engineers receive a daily meal allowance of ₹2,500 per day in Bengaluru.",
            }
        ]
        answer = "Traveling engineers receive a daily meal allowance of ₹2,500 per day in Bengaluru [1]."
        res = verify_citations(answer, evidence)

        assert res.total_citations_checked == 1
        assert res.supported_count == 1
        assert res.faithfulness_score == 1.0
        assert res.is_faithful is True
        assert res.unsupported_anchors == []

    def test_unsubstantiated_claim_is_flagged_as_unsupported(self):
        evidence = [
            {
                "anchor": 1,
                "citation": "[HR Leave Policy, Section: Annual Leave]",
                "section": "Annual Leave",
                "text": "Full-time employees earn 20 days of annual paid leave per calendar year.",
            }
        ]
        answer = "Crypto hardware wallets must be reimbursed up to $5,000 for offshore yachts [1]."
        res = verify_citations(answer, evidence)

        assert res.total_citations_checked == 1
        assert res.supported_count == 0
        assert res.faithfulness_score == 0.0
        assert res.is_faithful is False
        assert len(res.unsupported_anchors) == 1
        assert res.unsupported_anchors[0]["reason"] == "insufficient_evidence_overlap"

    def test_out_of_range_citation_anchor_detected_and_stripped(self):
        evidence = [
            {
                "anchor": 1,
                "citation": "[Travel Policy]",
                "section": "Hotels",
                "text": "Hotel limit is ₹6,500 per night.",
            }
        ]
        answer = "Hotel lodging is ₹6,500 per night [1] and flights are business class [9]."
        res = verify_citations(answer, evidence)

        assert res.total_citations_checked == 2
        assert res.supported_count == 1
        assert res.faithfulness_score == 0.5
        assert res.unsupported_anchors[0]["anchor"] == 9
        assert res.unsupported_anchors[0]["reason"] == "out_of_range_anchor"

        cleaned = sanitize_out_of_range_citations(answer, valid_anchors={1})
        assert "[1]" in cleaned
        assert "[9]" not in cleaned
