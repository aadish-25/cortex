"""A citation its chunk does not support loses its [n] marker; the sentence itself stays."""
from backend.core.config import settings
from backend.services.retrieval import reranker_service
from backend.services.retrieval.citation_verifier import (
    _split_claims,
    remove_unsupported_citations,
    verify_citations,
)

_LEAVE = {
    "anchor": 1,
    "citation": "[HR Leave Policy]",
    "section": "Leave > Employees > Maternity",
    "text": "Employees are entitled to 26 weeks of paid maternity leave after completing 80 days of service.",
}
_TRAVEL = {
    "anchor": 2,
    "citation": "[Engineering Travel Policy]",
    "section": "Meals",
    "text": "Daily meal allowance is Rs 2,500 per day for traveling engineers in Bengaluru.",
}


def _clean(answer: str, evidence) -> str:
    result = verify_citations(answer, evidence)
    return remove_unsupported_citations(answer, result.unsupported_anchors)


def test_unsupported_claim_loses_marker_and_keeps_sentence():
    answer = "Daily meal allowance is Rs 2,500 per day for traveling engineers in Mumbai [2]."
    assert _clean(answer, [_LEAVE, _TRAVEL]) == (
        "Daily meal allowance is Rs 2,500 per day for traveling engineers in Mumbai."
    )


def test_legitimate_paraphrase_keeps_its_citation():
    # Reworded, not copied: the overlap check must not strip a correct citation.
    answer = "New mothers receive 26 weeks of paid leave once they have worked 80 days [1]."
    result = verify_citations(answer, [_LEAVE])
    assert result.is_faithful is True
    assert remove_unsupported_citations(answer, result.unsupported_anchors) == answer


def test_only_the_failing_anchor_in_a_group_is_dropped():
    answer = "Employees get 26 weeks of paid maternity leave after 80 days of service [1, 2]."
    assert _clean(answer, [_LEAVE, _TRAVEL]) == (
        "Employees get 26 weeks of paid maternity leave after 80 days of service [1]."
    )


def test_sentence_needing_both_sources_keeps_both():
    answer = (
        "Employees get 26 weeks of paid maternity leave [1], while the daily meal allowance for "
        "engineers in Bengaluru is Rs 2,500 [2]."
    )
    assert _clean(answer, [_LEAVE, _TRAVEL]) == answer


def test_same_anchor_in_a_supported_sentence_is_kept():
    answer = (
        "Employees get 26 weeks of paid maternity leave after 80 days of service [1]. "
        "The allowance for engineers in Bengaluru is Rs 2,500 a day [1]. "
        "Meal allowance is Rs 2,500 per day for engineers in Bengaluru [2]."
    )
    assert _clean(answer, [_LEAVE, _TRAVEL]) == (
        "Employees get 26 weeks of paid maternity leave after 80 days of service [1]. "
        "The allowance for engineers in Bengaluru is Rs 2,500 a day. "
        "Meal allowance is Rs 2,500 per day for engineers in Bengaluru [2]."
    )


def test_bullets_and_line_breaks_survive_removal():
    answer = (
        "Here is what applies:\n"
        "- Employees get 26 weeks of paid maternity leave after 80 days of service [1].\n"
        "- Engineers in Mumbai get Rs 9,000 a day for meals [2].\n"
    )
    assert _clean(answer, [_LEAVE, _TRAVEL]) == (
        "Here is what applies:\n"
        "- Employees get 26 weeks of paid maternity leave after 80 days of service [1].\n"
        "- Engineers in Mumbai get Rs 9,000 a day for meals.\n"
    )


def test_nothing_flagged_leaves_text_untouched():
    answer = "Employees get 26 weeks of paid maternity leave after 80 days of service [1]."
    assert remove_unsupported_citations(answer, []) == answer
    # Entries without a claim index (older saved data) are ignored rather than guessed at.
    assert remove_unsupported_citations(answer, [{"anchor": 1, "reason": "x"}]) == answer


def test_claim_splitting_is_unchanged():
    answer = "  First claim [1].  Second claim [2]!\n\n- Bullet three [1]\n"
    assert _split_claims(answer) == ["First claim [1].", "Second claim [2]!", "- Bullet three [1]"]


def test_relative_rerank_cutoff_is_gone():
    assert not hasattr(reranker_service, "apply_relative_cutoff")
    assert not hasattr(settings, "RERANK_RELATIVE_CUTOFF")
