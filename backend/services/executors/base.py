"""Shared types for executors.

An executor runs one part of a plan (one route). Every executor module has the same two functions:

    async def run(task: PlanTask, ctx: ExecutorContext) -> tuple[Any, List[str]]
        Does the work and returns (output, citation urls/labels).

    def render(output: Any, book: EvidenceBook) -> str
        Turns that output into the evidence text synthesis reads. Document and web sources get
        numbered anchors through `book`, which is how [1], [2] citations map back to chunks.

The orchestrator only knows the registry in executors/__init__.py, never the executors' internals.
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from qdrant_client import QdrantClient
from sqlalchemy.ext.asyncio import AsyncSession

from backend.models.chat import ChatMessage, UpstreamContext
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


@dataclass
class EvidenceBook:
    """Numbers sources across all parts of a turn: [1], [2] ... in the order synthesis sees them."""
    citation_map: Dict[int, str] = field(default_factory=dict)
    evidence_chunks: List[Dict[str, Any]] = field(default_factory=list)

    def add(
        self,
        citation: str,
        text: str,
        chunk_id: str = "",
        section: str = "",
        department: str = "",
        score: Optional[float] = None,
        web: Optional[Dict[str, str]] = None,
    ) -> int:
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
        })
        if web:
            # Kept server-side with the answer, so a follow-up can reuse the same web sources.
            self.evidence_chunks[-1]["web"] = web
        return anchor


def render_status(output: Any) -> Optional[str]:
    """Common status dicts every executor can return. None when `output` is not one of them."""
    if not isinstance(output, dict):
        return None
    status = output.get("status")
    message = output.get("message") or ""
    if status == "ACCESS_DENIED":
        return f"**Access Notice:** {message or 'Access denied.'}"
    if status in ("ERROR", "RATE_LIMITED", "TOOL_ERROR"):
        return f"### Tool Execution Notice\n{escape_external_untrusted_content(str(message or 'The tool reported an error.'))}"
    if status == "INVALID_QUERY":
        return f"> {message}"
    return None
