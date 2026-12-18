"""Every citation marker variant a model writes becomes the canonical [n] the rest of the pipeline reads."""
import pytest

from backend.services.retrieval.citation_markers import (
    CitationMarkerStream,
    normalize_citation_markers,
)
from backend.services.retrieval.citation_verifier import (
    sanitize_out_of_range_citations,
    verify_citations,
)


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("applies to each chunk 【2】.", "applies to each chunk [2]."),
        ("x 【1】【4】", "x [1][4]"),
        ("［１］", "[1]"),
        ("【2†source】", "[2]"),
        ("【1， 3】", "[1][3]"),
        ("【1、3】", "[1][3]"),
        ("〔7〕", "[7]"),
        ("[５]", "[5]"),
        ("[^3] more", "[3] more"),
        ("[1,2]", "[1][2]"),
        ("[1][3]", "[1][3]"),
        ("[1]", "[1]"),
    ],
)
def test_variants_become_canonical(raw, expected):
    assert normalize_citation_markers(raw) == expected


@pytest.mark.parametrize(
    "text",
    [
        "【Note】 stays",
        "[link](https://example.com)",
        "[^1]: a footnote definition",
        "【1]",  # mismatched brackets
        "",
    ],
)
def test_non_markers_are_left_alone(text):
    assert normalize_citation_markers(text) == text


def test_normalize_is_idempotent():
    once = normalize_citation_markers("a 【1】 b ［２, 3］")
    assert normalize_citation_markers(once) == once == "a [1] b [2][3]"


def _stream(tokens):
    stream = CitationMarkerStream()
    shown = [stream.feed(t) for t in tokens]
    shown.append(stream.flush())
    return shown


def test_stream_joins_marker_split_across_tokens():
    shown = _stream(["chunk ", "【", "1", ", 3", "】. Done"])
    assert "".join(shown) == "chunk [1][3]. Done"
    # The opener is held back, never shown half-written.
    assert all("【" not in piece for piece in shown)


def test_stream_releases_brackets_that_are_not_markers():
    shown = _stream(["see [", "link](u) and 【No", "te】"])
    assert shown[0] == "see "  # "[" could still open a marker
    assert shown[1] == "[link](u) and 【No"  # "link"/"No" cannot: released at once
    assert "".join(shown) == "see [link](u) and 【Note】"


def test_stream_flushes_unclosed_tail():
    assert "".join(_stream(["end 【4"])) == "end 【4"


def test_stream_output_matches_whole_text_normalization():
    text = "Fee is ₹67,20,000/yr 【3】. Ingest 【1†source】 and [^2] ok [x](y)."
    for size in (1, 2, 3, 5, 8):
        tokens = [text[i:i + size] for i in range(0, len(text), size)]
        assert "".join(_stream(tokens)) == normalize_citation_markers(text)


_CHUNKS = [
    {
        "anchor": 1,
        "citation": "[SOW]",
        "section": "Pricing",
        "text": "The AWS India COGS ceiling is 67,20,000 per year for the Meridian deployment.",
    },
]


def test_normalized_markers_reach_the_verifier_and_sanitizer():
    raw = "The AWS India COGS ceiling is 67,20,000 per year 【1】. Unrelated claim 【9】."
    text = normalize_citation_markers(raw)
    # Out-of-range [9] is now seen and dropped; before, 【9】 slipped through untouched.
    text = sanitize_out_of_range_citations(text, {1})
    assert "9" not in text.split("year")[1]
    result = verify_citations(text, _CHUNKS)
    assert result.total_citations_checked == 1
    assert result.supported_count == 1
