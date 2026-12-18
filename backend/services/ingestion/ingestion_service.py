from dataclasses import dataclass
import io
import logging
import re
from typing import List, Optional
from docx import Document as DocxDocument
from pypdf import PdfReader

logger = logging.getLogger(__name__)


@dataclass
class ParsedSection:
    text: str
    section: str
    page_number: Optional[int] = None

    def get_citation_label(self, doc_title: str) -> str:
        """
        Formats citation accurately without inventing fake page numbers (Decision D15):
        - For PDFs with real pages: '[Document Title, p. 3]'
        - For Markdown / DOCX / TXT: '[Document Title, Section: Leave Entitlements]'
        """
        if self.page_number is not None:
            return f"[{doc_title}, p. {self.page_number}]"
        # The full heading path lives in the chunk header; the citation keeps the leaf.
        leaf = self.section.split(SECTION_PATH_SEPARATOR)[-1]
        return f"[{doc_title}, Section: {leaf}]"


SECTION_PATH_SEPARATOR = " > "


class HeadingPath:
    """Tracks the chain of open headings so every section carries its full path.

    "Leave Policy > Contractors > Notice Period" tells the reranker and the
    synthesis model which branch of the document a chunk came from, which is
    what separates two near-identical clauses (contractor vs employee).
    """

    def __init__(self, root: str):
        self.root = root
        self._stack: List[tuple[int, str]] = []

    def push(self, level: int, title: str) -> None:
        title = title.strip().rstrip(":")
        if not title:
            return
        while self._stack and self._stack[-1][0] >= level:
            self._stack.pop()
        self._stack.append((level, title))

    @property
    def path(self) -> str:
        if not self._stack:
            return self.root
        return SECTION_PATH_SEPARATOR.join(title for _, title in self._stack)


class _SectionCollector:
    """Buffers body lines and emits one ParsedSection per heading change."""

    def __init__(self, headings: HeadingPath):
        self.headings = headings
        self.sections: List[ParsedSection] = []
        self._lines: List[str] = []

    def add(self, line: str) -> None:
        self._lines.append(line)

    def flush(self, page_number: Optional[int] = None) -> None:
        text = "\n".join(self._lines).strip()
        if text:
            self.sections.append(ParsedSection(text=text, section=self.headings.path, page_number=page_number))
        self._lines = []

    def heading(self, level: int, title: str, page_number: Optional[int] = None) -> None:
        self.flush(page_number)
        self.headings.push(level, title)


_NUMBERED_HEADING = re.compile(r"^(\d+(?:\.\d+)*)\.?\s+[A-Z]")
_KEYWORD_HEADING = re.compile(r"^(SECTION|ARTICLE|CHAPTER|PART)\s+[\dIVXLC]+", re.IGNORECASE)


def _numbered_level(line: str) -> Optional[int]:
    """'3.2 Leave' -> 2. Used for TXT and as a PDF hint."""
    match = _NUMBERED_HEADING.match(line)
    if not match or len(line) > 100 or line.endswith("."):
        return None
    return match.group(1).count(".") + 1


def parse_text(content: bytes) -> List[ParsedSection]:
    """Parse raw .txt files, keeping the heading path (numbering depth sets the level)."""
    text = content.decode("utf-8", errors="replace").strip()
    if not text:
        return []

    collector = _SectionCollector(HeadingPath("General Overview"))
    for line in text.splitlines():
        stripped = line.strip()
        if _KEYWORD_HEADING.match(stripped) and len(stripped) < 100:
            collector.heading(1, stripped)
        elif (level := _numbered_level(stripped)) is not None:
            collector.heading(level, stripped)
        elif stripped.isupper() and len(stripped) < 80 and not stripped.endswith("."):
            collector.heading(1, stripped)
        else:
            collector.add(line)
    collector.flush()

    if not collector.sections:
        collector.sections.append(ParsedSection(text=text, section=collector.headings.path, page_number=None))
    return collector.sections


def parse_markdown(content: bytes) -> List[ParsedSection]:
    """Parse .md files; the number of #s sets the heading level."""
    text = content.decode("utf-8", errors="replace").strip()
    if not text:
        return []

    collector = _SectionCollector(HeadingPath("Introduction"))
    in_code_block = False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_code_block = not in_code_block
            collector.add(line)
            continue
        header_match = None if in_code_block else re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", line)
        if header_match:
            collector.heading(len(header_match.group(1)), header_match.group(2))
        else:
            collector.add(line)
    collector.flush()

    if not collector.sections:
        collector.sections.append(ParsedSection(text=text, section=collector.headings.path, page_number=None))
    return collector.sections


# A line is a PDF heading when its font is clearly bigger than body text, or
# when it is bold, short and numbered ("3.2 Notice period").
PDF_HEADING_SIZE_RATIO = 1.15
PDF_HEADING_MAX_CHARS = 120


def _pdf_lines(page) -> List[dict]:
    """Group pdfplumber words into lines with their largest font size and boldness."""
    words = page.extract_words(keep_blank_chars=False, use_text_flow=True, extra_attrs=["size", "fontname"])
    lines: List[dict] = []
    for word in words:
        if lines and abs(word["top"] - lines[-1]["top"]) <= 2:
            line = lines[-1]
            line["text"] += " " + word["text"]
            line["size"] = max(line["size"], word["size"])
            line["bold"] = line["bold"] and "bold" in (word.get("fontname") or "").lower()
        else:
            lines.append({
                "top": word["top"],
                "text": word["text"],
                "size": word["size"],
                "bold": "bold" in (word.get("fontname") or "").lower(),
            })
    return lines


def _body_font_size(pages_lines: List[List[dict]]) -> float:
    """The font size that carries the most characters is the body size."""
    weight: dict[float, int] = {}
    for lines in pages_lines:
        for line in lines:
            size = round(line["size"], 1)
            weight[size] = weight.get(size, 0) + len(line["text"])
    return max(weight, key=lambda s: weight[s]) if weight else 0.0


def _parse_pdf_with_headings(content: bytes) -> List[ParsedSection]:
    import pdfplumber

    with pdfplumber.open(io.BytesIO(content)) as pdf:
        pages_lines = [_pdf_lines(page) for page in pdf.pages]

    body = _body_font_size(pages_lines)
    heading_sizes = sorted(
        {
            round(line["size"], 1)
            for lines in pages_lines
            for line in lines
            if body and line["size"] >= body * PDF_HEADING_SIZE_RATIO and len(line["text"]) <= PDF_HEADING_MAX_CHARS
        },
        reverse=True,
    )
    size_level = {size: idx + 1 for idx, size in enumerate(heading_sizes)}

    collector = _SectionCollector(HeadingPath("Document"))
    for page_idx, lines in enumerate(pages_lines):
        page_number = page_idx + 1
        for line in lines:
            text = line["text"].strip()
            size = round(line["size"], 1)
            if size in size_level and not text.endswith("."):
                collector.heading(size_level[size], text, page_number)
            elif line["bold"] and (level := _numbered_level(text)) is not None:
                collector.heading(len(size_level) + level, text, page_number)
            else:
                collector.add(line["text"])
        # Sections never cross a page so citations keep a real page number.
        collector.flush(page_number)
    return collector.sections


def _parse_pdf_plain(content: bytes) -> List[ParsedSection]:
    reader = PdfReader(io.BytesIO(content))
    pages: List[ParsedSection] = []
    for idx, page in enumerate(reader.pages):
        page_text = page.extract_text() or ""
        if page_text.strip():
            pages.append(ParsedSection(text=page_text.strip(), section=f"Page {idx + 1}", page_number=idx + 1))
    return pages


def parse_pdf(content: bytes) -> List[ParsedSection]:
    """Parse .pdf files with heading detection from font size, keeping real page numbers.

    Falls back to plain per-page text (section "Page N") when pdfplumber fails
    or finds no text.
    """
    try:
        sections = _parse_pdf_with_headings(content)
        if sections:
            return sections
    except Exception:
        logger.warning("PDF heading detection failed; using plain page text", exc_info=True)
    return _parse_pdf_plain(content)


def _docx_heading_level(style_name: str) -> Optional[int]:
    if style_name == "Title":
        return 1
    match = re.match(r"^Heading\s*(\d+)", style_name)
    if match:
        return int(match.group(1)) + 1
    return None


def parse_docx(content: bytes) -> List[ParsedSection]:
    """Parse .docx files; Title/Heading N styles set the heading level."""
    doc = DocxDocument(io.BytesIO(content))
    collector = _SectionCollector(HeadingPath("Overview"))

    for para in doc.paragraphs:
        style_name = getattr(para.style, "name", "") or ""
        level = _docx_heading_level(style_name)
        if level is not None and para.text.strip():
            collector.heading(level, para.text)
        elif para.text.strip():
            collector.add(para.text.strip())

    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join([cell.text.strip() for cell in row.cells if cell.text.strip()])
            if row_text:
                collector.add(row_text)

    collector.flush()
    return collector.sections


def parse_file(filename: str, content: bytes) -> List[ParsedSection]:
    """Dispatch content parsing based on file extension."""
    lower_name = filename.lower()
    if lower_name.endswith(".md"):
        return parse_markdown(content)
    elif lower_name.endswith(".txt"):
        return parse_text(content)
    elif lower_name.endswith(".pdf"):
        return parse_pdf(content)
    elif lower_name.endswith(".docx"):
        return parse_docx(content)
    return parse_text(content)
