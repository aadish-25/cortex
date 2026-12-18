"""
Canonical citation markers.

The rest of the pipeline (citation verifier, out-of-range sanitizer, Sources panel, UI chips)
reads one form only: ASCII `[n]`, one number per bracket (`[1][3]`). Models do not always write that form: some emit
CJK lenticular brackets (`【1】`), fullwidth brackets or digits (`［１］`), OpenAI-style tails
(`【2†source】`) or footnote carets (`[^3]`). Anything in those forms used to slip past every
check: never verified, never removed when out of range, shown as plain text, and missing from
the Sources list.

`normalize_citation_markers` rewrites those variants into the canonical form, and
`CitationMarkerStream` does the same over a token stream, holding back only the few characters
of a marker that has opened but not yet closed, so markers split across tokens are still caught.
Brackets whose content is not purely source numbers (`【Note】`, `[link](url)`) are left alone.
"""

import re

# Opening bracket -> closing bracket, for every bracket a citation has been seen in.
_BRACKETS = {
    "[": "]",
    "【": "】",  # 【 】
    "［": "］",  # ［ ］
    "〔": "〕",  # 〔 〕
    "〖": "〗",  # 〖 〗
    "〚": "〛",  # 〚 〛
    "⟦": "⟧",  # ⟦ ⟧
}
_OPENERS = "".join(_BRACKETS)
_CLOSERS = "".join(_BRACKETS.values())

_DIGIT = r"[0-9０-９]"
_SEP = r"[ \t]*[,，、;；][ \t]*"
# Optional footnote caret, numbers, optional "†source"/"†L1-L4" style tail.
_MARKER_BODY = rf"\^?[ \t]*({_DIGIT}+(?:{_SEP}\^?{_DIGIT}+)*)[ \t]*(?:†[^{re.escape(_CLOSERS)}\n]*)?"
_MARKER_RE = re.compile(
    rf"([{re.escape(_OPENERS)}])[ \t]*{_MARKER_BODY}([{re.escape(_CLOSERS)}])"
)
# What may follow an opener while the marker is still being streamed.
_PARTIAL_BODY_RE = re.compile(
    rf"^[ \t]*\^?[ \t]*(?:{_DIGIT}+(?:[ \t]*[,，、;；][ \t]*\^?[ \t]*{_DIGIT}*)*[ \t]*(?:†[^{re.escape(_CLOSERS)}\n]*)?)?$"
)
_FULLWIDTH_DIGITS = str.maketrans("０１２３４５６７８９", "0123456789")
_MAX_HELD_CHARS = 40


def _replace(match: re.Match) -> str:
    opener, numbers, closer = match.group(1), match.group(2), match.group(3)
    if _BRACKETS[opener] != closer:
        return match.group(0)
    # A markdown footnote definition "[^1]: text" is not a citation.
    if match.group(0)[1:].lstrip().startswith("^") and match.string[match.end():match.end() + 1] == ":":
        return match.group(0)
    parts = re.split(r"[,，、;；]", numbers.translate(_FULLWIDTH_DIGITS))
    nums = [p.strip().lstrip("^").strip() for p in parts]
    nums = [n for n in nums if n.isdigit()]
    if not nums:
        return match.group(0)
    return "".join(f"[{int(n)}]" for n in nums)


def normalize_citation_markers(text: str) -> str:
    """Rewrites every citation marker variant in `text` to `[n]`, lists to `[n][m]`. Idempotent."""
    if not text:
        return text
    return _MARKER_RE.sub(_replace, text)


class CitationMarkerStream:
    """Normalizes citation markers in streamed text without waiting for the whole answer.

    `feed` returns the text that is safe to show now; a trailing marker that has opened but not
    closed stays buffered until it closes, stops looking like a marker, or grows past a few dozen
    characters. `flush` returns whatever is left at the end of the stream.
    """

    def __init__(self) -> None:
        self._pending = ""

    def _held_from(self, text: str) -> int:
        """Index of an unclosed trailing opener that could still become a marker, else -1."""
        start = max(text.rfind(ch) for ch in _OPENERS)
        if start < 0 or len(text) - start > _MAX_HELD_CHARS:
            return -1
        tail = text[start + 1:]
        if any(ch in _CLOSERS for ch in tail) or not _PARTIAL_BODY_RE.match(tail):
            return -1
        return start

    def feed(self, token: str) -> str:
        if not token:
            return ""
        text = self._pending + token
        held = self._held_from(text)
        if held < 0:
            self._pending = ""
            return normalize_citation_markers(text)
        self._pending = text[held:]
        return normalize_citation_markers(text[:held])

    def flush(self) -> str:
        text, self._pending = self._pending, ""
        return normalize_citation_markers(text)
