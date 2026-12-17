"""Heading paths in parsed sections."""
from backend.services.ingestion.ingestion_service import (
    HeadingPath,
    _docx_heading_level,
    parse_markdown,
    parse_text,
)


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
