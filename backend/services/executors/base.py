"""Shared types for executors.

An executor runs one part of a plan (one route). Every executor module has the same two functions:

    async def run(task: PlanTask, ctx: ExecutorContext) -> tuple[Any, List[str]]
        Does the work and returns (output, citation urls/labels).

    def render(output: Any, book: EvidenceBook) -> str
        Turns that output into the evidence text synthesis reads. Document and web sources get
        numbered anchors through `book`, which is how [1], [2] citations map back to chunks.

A connector executor (Drive, GitHub, Jira) also declares `CONNECTORS`: what the user calls it
(`@drive`), when it is set up, and which parts belong to it. The router only uses a connector when
the user's current message names it, and the chat box offers `@name` for the set-up ones.

The orchestrator only knows the registry in executors/__init__.py, never the executors' internals.
"""
import re
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

from qdrant_client import QdrantClient
from sqlalchemy.ext.asyncio import AsyncSession

from backend.models.chat import ChatMessage, PlanTask, PlanTaskType, UpstreamContext
from backend.models.user import User
from backend.services.orchestration.turn_trace import TurnTrace
from backend.services.orchestration.web_search_service import escape_external_untrusted_content


@dataclass
class ExecutorContext:
    client: QdrantClient
    session: AsyncSession
    user: User
    trace: TurnTrace
    history: List[ChatMessage] = field(default_factory=list)
    upstream: UpstreamContext = field(default_factory=UpstreamContext)
    top_k: int = 5
    # Chunk ids of the earlier answer an "explain in detail" follow-up refers to.
    seed_chunk_ids: List[str] = field(default_factory=list)
    # Web results ({title, url, snippet}) the earlier answer used, for a follow-up on a web answer.
    seed_web: List[Dict[str, str]] = field(default_factory=list)
    # Documents this conversation is about (doc_scope.DocScope); document search tries them first.
    scope: Any = None
    # The user's own message for this turn. The semantic cache is keyed on it, not on the
    # router's rewrite, which changes from one run to the next.
    user_text: str = ""
    # The turn may use the semantic cache: one fresh document question, no follow-up.
    cacheable: bool = False


@dataclass(frozen=True)
class ConnectorField:
    """One setting an admin can enter for a connector on the Connectors page."""
    key: str                    # stored under this name: connector_store.value(connector, key)
    label: str
    secret: bool = False        # encrypted at rest, write-only (never sent back to the browser)
    required: bool = False
    kind: str = "text"          # text | url | json
    env: Optional[str] = None   # the .env setting used when nothing is saved
    help: str = ""
    advanced: bool = False      # optional, shown folded under "Advanced"; Cortex works it out otherwise


@dataclass(frozen=True)
class Connector:
    """An outside tool the user turns on by naming it in the message ("drive", "@drive")."""
    name: str                # the mention, lowercase: "drive" -> "@drive"
    label: str               # shown in the chat box: "Google Drive"
    route: PlanTaskType
    description: str         # what the router reads about it
    # Whether a planned part is this connector's work (most own their whole route).
    claims: Callable[[PlanTask], bool]
    # Credentials or a token are present, so calls can reach the service.
    is_configured: Callable[[], bool]
    # (allowed, reason) for one user, checked before any call.
    access: Callable[[Any], Tuple[bool, str]]
    # Facts about this connector for one user ("Jira spaces: ENG for engineering ..."), shown to the
    # model when the user asks what Cortex can do or reach. No network call; None = nothing to add.
    facts: Optional[Callable[[Any], str]] = None
    # What the Connectors page shows and saves. Adding a connector = one descriptor like this.
    fields: Tuple[ConnectorField, ...] = ()
    # One harmless read call: (ok, message for the admin). Never returns or logs a secret.
    test: Optional[Callable[[], Awaitable[Tuple[bool, str]]]] = None


class CortexNote(str):
    """Text Cortex's own code wrote about the turn (an access notice, a clarification request, a
    ticket draft, a tool error), as opposed to content that was found.

    A render() that returns one of these sends it to <cortex_notes>, not <retrieved_context>.
    Synthesis acts on these notes only inside <cortex_notes>, a tag no document can open or
    close, so a document that copies a note's wording is still just document text. Any outside
    text quoted in a note (a file name, an upstream error) must already be escaped.
    """


@dataclass
class EvidenceBook:
    """Numbers sources across all parts of a turn: [1], [2] ... in the order synthesis sees them."""
    citation_map: Dict[int, str] = field(default_factory=dict)
    evidence_chunks: List[Dict[str, Any]] = field(default_factory=list)
    # Cortex's own notes for this turn (see CortexNote), shown to synthesis in <cortex_notes>.
    notes: List[str] = field(default_factory=list)

    def has_chunk(self, chunk_id: str) -> bool:
        return bool(chunk_id) and any(c.get("chunk_id") == chunk_id for c in self.evidence_chunks)

    def note(self, text: str) -> None:
        if text and text.strip():
            self.notes.append(text.strip())

    def add(
        self,
        citation: str,
        text: str,
        chunk_id: str = "",
        section: str = "",
        department: str = "",
        score: Optional[float] = None,
        web: Optional[Dict[str, str]] = None,
        document_id: str = "",
    ) -> int:
        if chunk_id:
            # Two parts of one turn often find the same chunk: one source, one number.
            for existing in self.evidence_chunks:
                if existing.get("chunk_id") == chunk_id:
                    if score is not None and (existing.get("score") or 0) < score:
                        existing["score"] = score
                    return int(existing["anchor"])
        anchor = len(self.citation_map) + 1
        self.citation_map[anchor] = citation
        self.evidence_chunks.append({
            "anchor": anchor,
            "chunk_id": chunk_id,
            "citation": citation,
            "section": section,
            "department": department,
            "text": text,
            "score": score,
            "document_id": document_id,
        })
        if web:
            # Kept server-side with the answer, so a follow-up can reuse the same web sources.
            self.evidence_chunks[-1]["web"] = web
        return anchor


def render_status(output: Any) -> Optional[str]:
    """Common status dicts every executor can return, as Cortex notes. None when `output` is not one
    of them."""
    if not isinstance(output, dict):
        return None
    status = output.get("status")
    message = output.get("message") or ""
    if status == "ACCESS_DENIED":
        return CortexNote(f"**Access Notice:** {escape_external_untrusted_content(str(message or 'Access denied.'))}")
    if status in ("ERROR", "RATE_LIMITED", "TOOL_ERROR"):
        return CortexNote(f"### Tool Execution Notice\n{escape_external_untrusted_content(str(message or 'The tool reported an error.'))}")
    if status == "INVALID_QUERY":
        return CortexNote(f"Query Notice: {escape_external_untrusted_content(str(message))}")
    return None


_TERM_RE = re.compile(r"[a-z0-9]{3,}")


def relevant_excerpt(text: str, query: str, budget: int = 6000, window: int = 800) -> str:
    """The parts of a long text that match the query, in document order, at most `budget` chars.

    Short texts come back whole. A long text is cut into windows; windows are ranked by how many of
    the query's terms they contain (rarer terms count more), and the best ones are kept. Nothing
    matching falls back to the opening of the text. This is how a whole opened file is searched
    instead of only its first few thousand characters.
    """
    text = text or ""
    if len(text) <= budget:
        return text
    windows = [text[i:i + window] for i in range(0, len(text), window)]
    terms = set(_TERM_RE.findall((query or "").lower()))
    if not terms:
        return text[:budget]
    lowered = [w.lower() for w in windows]
    df = {t: sum(1 for w in lowered if t in w) for t in terms}
    scores = [sum(1.0 / df[t] for t in terms if df[t] and t in w) for w in lowered]
    if not any(scores):
        return text[:budget]
    keep = max(1, budget // window)
    best = sorted(sorted(range(len(windows)), key=lambda i: -scores[i])[:keep])
    best = [i for i in best if scores[i] > 0] or best[:1]
    pieces: List[str] = []
    prev = None
    for i in best:
        if prev is not None and i != prev + 1:
            pieces.append("\n[...]\n")
        pieces.append(windows[i])
        prev = i
    return "".join(pieces)
