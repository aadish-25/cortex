"""Heading paths in parsed sections and the relative rerank cutoff."""
from backend.services.ingestion.ingestion_service import (
    HeadingPath,
    _docx_heading_level,
    parse_markdown,
    parse_text,
)
from backend.services.retrieval.reranker_service import ScoredChunk, apply_relative_cutoff


def test_heading_path_pops_siblings_and_deeper_levels():
    path = HeadingPath("Root")
    assert path.path == "Root"
    path.push(1, "Leave")
    path.push(2, "Employees")
    path.push(3, "Notice")
    assert path.path == "Leave > Employees > Notice"
    path.push(2, "Contractors:")
    assert path.path == "Leave > Contractors"


def test_markdown_sections_carry_full_path_and_ignore_code_blocks():
    md = b"# Leave\nintro\n## Employees\n30 days\n## Contractors\n7 days\n```\n# not a heading\n```\n"
    sections = parse_markdown(md)
    assert [s.section for s in sections] == ["Leave", "Leave > Employees", "Leave > Contractors"]
    assert "# not a heading" in sections[-1].text
    # Citation keeps the leaf; the chunk header gets the whole path.
    assert sections[-1].get_citation_label("Policy") == "[Policy, Section: Contractors]"


def test_text_numbering_depth_sets_level():
    txt = b"1. Employees\nbody\n1.1 Notice\nbody2\n2. Contractors\nbody3\n"
    sections = parse_text(txt)
    assert [s.section for s in sections] == ["1. Employees", "1. Employees > 1.1 Notice", "2. Contractors"]


def test_docx_heading_levels():
    assert _docx_heading_level("Title") == 1
    assert _docx_heading_level("Heading 1") == 2
    assert _docx_heading_level("Heading 3") == 4
    assert _docx_heading_level("Normal") is None


def _chunk(score: float) -> ScoredChunk:
    return ScoredChunk(chunk_id=str(score), text="t", citation="c", section="s",
                       department="d", clearance_level="PUBLIC", score=score, payload={})


def test_relative_cutoff_keeps_top_and_drops_weak_neighbours():
    kept, cut = apply_relative_cutoff([_chunk(0.9), _chunk(0.6), _chunk(0.3)], ratio=0.5)
    assert [c.score for c in kept] == [0.9, 0.6]
    assert cut == 1


def test_relative_cutoff_off_or_empty():
    chunks = [_chunk(0.9), _chunk(0.1)]
    assert apply_relative_cutoff(chunks, ratio=0) == (chunks, 0)
    assert apply_relative_cutoff([], ratio=0.5) == ([], 0)
