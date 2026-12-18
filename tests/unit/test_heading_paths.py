"""Heading paths in parsed sections."""
from backend.services.ingestion.chunking_service import stamp_identity_header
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


def test_chunk_header_does_not_repeat_the_title_in_the_section_path():
    """A document's top heading usually is its title. Saying it twice lowers reranker scores."""
    header = stamp_identity_header("Leave Policy", 1, "HR", "Leave Policy > Contractors > Notice", "x")
    assert "Section: Contractors > Notice]" in header
    # Case and punctuation differences are the same title.
    assert "Section: Notice]" in stamp_identity_header("leave-policy", 1, "HR", "Leave Policy > Notice", "x")


def test_chunk_header_keeps_paths_that_do_not_start_with_the_title():
    assert "Section: Leave > Contractors]" in stamp_identity_header("Handbook", 1, "HR", "Leave > Contractors", "x")
    # A section that is only the title stays, so the header never has an empty section.
    assert "Section: Leave Policy]" in stamp_identity_header("Leave Policy", 1, "HR", "Leave Policy", "x")
