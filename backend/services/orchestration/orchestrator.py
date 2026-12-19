"""Orchestrator: runs one chat turn's work, from routing to the evidence synthesis will read.

    message ─► router (1 LLM call: split into parts, route, standalone queries)
                 └─ parts ─► executors (parallel; a part with depends_on waits for its inputs)
                               └─► a Drive search found files but read none? read the best match
                               └─► evidence + confidence (+ leftover queries) for synthesis

Small talk is a normal GENERAL_KNOWLEDGE part: it runs and is answered by synthesis like any other.
Follow-ups need nothing special: the router writes them as standalone queries.

The router decides what to do; the orchestrator does it and owns everything that needs results or
rules: running and waiting, step limits, confidence from evidence, which chunks an answer used
(saved on the message), and the debug trace.
"""
import asyncio
import re
from dataclasses import dataclass, field
import logging
import time
from typing import Any, Awaitable, Callable, Dict, List, Optional

from qdrant_client import QdrantClient
from sqlalchemy.ext.asyncio import AsyncSession

from backend.db.database import async_session
from backend.models.chat import ChatMessage, ChatRole, ExecutionPlan, PlanTask, PlanTaskType, ToolAction
from backend.models.user import User
from backend.services.executors import ExecutorContext, render_evidence, run_part
from backend.services.executors.upstream import extract_upstream_context
from backend.services.orchestration.router import (
    MAX_PARTS_PER_TURN,
    RouterUnavailableError,
    part_signature,
    RouterBadReplyError,
    route_message,
)
from backend.services.orchestration.turn_trace import FailureReason, TurnTrace
from backend.services.retrieval.reranker_service import ConfidenceLevel
from backend.services.retrieval.retrieval_service import SearchResult

logger = logging.getLogger(__name__)

# One ceiling for the whole turn, shared with the router: router parts plus file reads.
MAX_TOTAL_PARTS = MAX_PARTS_PER_TURN
MAX_FILE_READS = 3

# Executor statuses that mean the tool itself failed (not "searched and found nothing relevant").
_FAILED_STATUSES = {"SEARCH_UNAVAILABLE", "TOOL_ERROR", "ERROR", "RATE_LIMITED"}

StepCallback = Callable[[Dict[str, Any]], Awaitable[None]]


@dataclass
class OrchestratorResponse:
    plan: ExecutionPlan
    # Found content for synthesis (<retrieved_context>): documents, web results, tool output.
    final_response: str
    # Cortex's own notes for synthesis (<cortex_notes>): access notices, clarification requests,
    # ticket drafts, tool errors, the not-found sentence. Kept apart so a document can't fake one.
    notes: str = ""
    citations: List[str] = field(default_factory=list)
    citation_map: Dict[int, str] = field(default_factory=dict)
    evidence_chunks: List[Dict[str, Any]] = field(default_factory=list)
    action_draft: Optional[Dict[str, Any]] = None
    confidence: ConfidenceLevel = ConfidenceLevel.HIGH
    reranker_scores: List[float] = field(default_factory=list)
    top_reranker_score: Optional[float] = None
    reranker_model: Optional[str] = None
    # Routes that produced this answer, e.g. "INTERNAL_RAG" or "INTERNAL_RAG+STRUCTURED_LOOKUP".
    route: str = ""
    # Server-side record saved on the assistant message (chunk ids, scores, standalone queries).
    evidence_record: Dict[str, Any] = field(default_factory=dict)
    # Routes whose tool failed this turn (document search excluded: it has its own not-found reply).
    unavailable_routes: List[str] = field(default_factory=list)
    # Every part failed and there is no draft: nothing for synthesis to work from.
    sources_unavailable: bool = False
    # Questions past MAX_PARTS_PER_TURN (router-written queries). Not run: the answer lists them and
    # asks the user to send them again.
    leftover_queries: List[str] = field(default_factory=list)


def _step_message(task: PlanTask) -> tuple[str, str]:
    """Stage name and progress line shown while a part runs."""
    if task.type == PlanTaskType.INTERNAL_RAG:
        return "hybrid_search", "Searching company documents"
    if task.type == PlanTaskType.GITHUB_SEARCH:
        return "github_search", "Looking through the GitHub repository"
    if task.type == PlanTaskType.DRIVE_SEARCH:
        return "drive_search", "Searching Google Drive"
    if task.type == PlanTaskType.STRUCTURED_LOOKUP:
        if task.tool_action == ToolAction.JIRA_GET_ISSUE:
            return "sql_lookup", "Fetching the Jira ticket"
        return "sql_lookup", "Reading your records"
    if task.type == PlanTaskType.EXTERNAL_WEB:
        return "web_search", "Searching the web"
    if task.type == PlanTaskType.ACTION_WORKFLOW:
        return "action_workflow", "Preparing a ticket draft"
    if task.type == PlanTaskType.ADMIN_OPERATION:
        return "admin_operation", "Running an admin check"
    return "general_knowledge", "Thinking it over"


def _read_found_files(
    last_round: List[PlanTask], outputs: Dict[int, Any], next_id: int, budget: int, seen: set,
) -> List[PlanTask]:
    """Drive parts that found files but read none: add a part that reads the best match.

    A listing the user asked for (drive_list) is already the answer and is left alone.
    """
    new: List[PlanTask] = []
    for t in last_round:
        if len(new) >= budget:
            break
        out = outputs.get(t.id)
        if t.type != PlanTaskType.DRIVE_SEARCH or t.tool_action == ToolAction.DRIVE_LIST or not isinstance(out, dict):
            continue
        files = [f for f in out.get("files") or [] if isinstance(f, dict) and f.get("id")]
        if not files or out.get("opened_file"):
            continue
        read = PlanTask(
            id=next_id + len(new), type=PlanTaskType.DRIVE_SEARCH, query=t.query,
            tool_action=ToolAction.DRIVE_READ_FILE, depends_on=[t.id],
            file_name=str(files[0].get("name") or "") or None,
        )
        sig = part_signature(read)
        if sig in seen:
            continue
        seen.add(sig)
        new.append(read)
    return new


def _tool_failed(task: PlanTask, outputs: Dict[int, Any]) -> bool:
    """The part's tool failed. Document search never counts: it has its own not-found reply."""
    if task.type == PlanTaskType.INTERNAL_RAG:
        return False
    o = outputs.get(task.id)
    return o is None or (isinstance(o, dict) and o.get("status") in _FAILED_STATUSES)


def _drop_empty_lookups(plan: ExecutionPlan, query: str, trace: TurnTrace) -> None:
    """A STRUCTURED_LOOKUP with no record type can only come back "UNKNOWN": drop it. If nothing is
    left, search the documents with the user's words."""
    dropped = [t for t in plan.tasks if t.type == PlanTaskType.STRUCTURED_LOOKUP and t.tool_action is None]
    if not dropped:
        return
    plan.tasks = [t for t in plan.tasks if t not in dropped]
    if not plan.tasks:
        plan.tasks = [PlanTask(id=1, type=PlanTaskType.INTERNAL_RAG, query=query.strip())]
    trace.warn("router.check", "Dropped a records lookup with no record type", parts=[t.query[:120] for t in dropped])


_QUERY_WORD_RE = re.compile(r"[a-z0-9]+")


def _keep_query_off_last_answer(plan: ExecutionPlan, history: List[ChatMessage], user_text: str, trace: TurnTrace) -> None:
    """A search query that is mostly the previous answer's own words searches for the answer, not
    the question (seen: a repeated question rewritten into the last reply). Use the user's words."""
    last = next((m for m in reversed(history) if m.role == ChatRole.ASSISTANT), None)
    if last is None or not user_text.strip():
        return
    answer_words = set(_QUERY_WORD_RE.findall(last.content.lower()))
    for i, t in enumerate(plan.tasks):
        if t.type != PlanTaskType.INTERNAL_RAG:
            continue
        words = _QUERY_WORD_RE.findall(t.query.lower())
        if len(words) < 10:
            continue
        overlap = sum(1 for w in words if w in answer_words) / len(words)
        user_overlap = sum(1 for w in words if w in set(_QUERY_WORD_RE.findall(user_text.lower()))) / len(words)
        if overlap >= 0.7 and overlap > user_overlap + 0.3:
            plan.tasks[i] = t.model_copy(update={"query": user_text.strip()})
            trace.warn("router.query", "Search query repeated the last answer; searching the user's words instead",
                       router_query=t.query[:200])


async def orchestrate_turn(
    client: QdrantClient,
    session: AsyncSession,
    user: User,
    query: str,
    history: Optional[List[ChatMessage]] = None,
    trace: Optional[TurnTrace] = None,
    retrieval_top_k: int = 5,
    on_step: Optional[StepCallback] = None,
) -> OrchestratorResponse:
    """Route, run and gather one turn. Raises RouterUnavailableError when no model can route."""
    history = list(history or [])
    trace = trace or TurnTrace()

    async def emit(stage: str, message: str) -> None:
        if on_step is not None:
            await on_step({"stage": stage, "message": message})

    # Connector settings saved on the admin page (cheap; reloads at most every few seconds).
    from backend.services.integrations.connector_store import connector_store
    await connector_store.refresh()

    # 1. Route
    await emit("routing", "Understanding your message")
    t0 = time.perf_counter()
    try:
        routed = await route_message(query=query, history=history, user_role=user.role.value)
    except RouterBadReplyError as exc:
        trace.error("router", "The model answered, but the router reply was unusable",
                    reason=FailureReason.ROUTER_BAD_REPLY, model_returned=exc.raw)
        raise
    except RouterUnavailableError as exc:
        trace.error("router", "No model could route the message", reason=FailureReason.ROUTER_DOWN, error=str(exc))
        raise
    plan = routed.plan
    trace.ok(
        "router",
        f"{len(plan.tasks)} part(s)",
        ms=round((time.perf_counter() - t0) * 1000.0, 1),
        parts=[{"id": t.id, "route": t.type.value, "query": t.query, "depends_on": t.depends_on or None}
               for t in plan.tasks],
        leftover_queries=routed.leftover_queries or None,
        tools_mentioned=routed.tools_mentioned or None,
    )
    if routed.connector_downgrades:
        trace.ok("router.connectors",
                 "Connector not named in this message; searched the documents instead",
                 moved=routed.connector_downgrades)
    _drop_empty_lookups(plan, query, trace)

    _keep_query_off_last_answer(plan, history, query, trace)

    # The cache is keyed on the router's standalone query, which already carries the conversation's
    # context, so it works on any turn. One document search per message only.
    cacheable = len(plan.tasks) == 1 and plan.tasks[0].type == PlanTaskType.INTERNAL_RAG

    # 2. Execute rounds
    outputs: Dict[int, Any] = {}
    all_citations: List[str] = []
    seen = {part_signature(t) for t in plan.tasks}

    async def run_one(task: PlanTask, isolated: bool) -> None:
        stage, message = _step_message(task)
        await emit(stage, message)
        upstream = extract_upstream_context({d: outputs[d] for d in task.depends_on if d in outputs})
        t_start = time.perf_counter()

        async def _go(db: AsyncSession) -> tuple[Any, List[str]]:
            ctx = ExecutorContext(
                client=client, session=db, user=user, trace=trace, history=history,
                upstream=upstream, top_k=retrieval_top_k, cacheable=cacheable,
            )
            return await run_part(task, ctx)

        try:
            if isolated:
                # Parallel parts each get their own session: an AsyncSession is not safe to share.
                async with async_session() as db:
                    output, cites = await _go(db)
            else:
                output, cites = await _go(session)
        except Exception as exc:
            logger.error("Executor %s failed for part %d", task.type.value, task.id, exc_info=True)
            trace.error(f"executor.{task.type.value.lower()}", "Executor crashed", reason=FailureReason.TOOL_ERROR, error=str(exc))
            output, cites = {"status": "TOOL_ERROR", "message": "This lookup failed unexpectedly."}, []
        task.status = "COMPLETED"
        task.output = output
        task.citations = cites
        outputs[task.id] = output
        all_citations.extend(cites)
        trace.ok(f"part.{task.id}", f"{task.type.value} finished", ms=round((time.perf_counter() - t_start) * 1000.0, 1))

    async def run_batch(batch: List[PlanTask]) -> None:
        pending = list(batch)
        while pending:
            ready = [t for t in pending if all(d in outputs for d in t.depends_on)]
            if not ready:  # unreachable dependencies: run the rest without them
                ready = pending
            await asyncio.gather(*(run_one(t, isolated=len(ready) > 1) for t in ready))
            pending = [t for t in pending if t.id not in outputs]

    await run_batch(list(plan.tasks))

    # 3. A Drive search that found files but read none: read the best match (file links are not an
    #    answer). The only extra round; everything else was planned by the router.
    budget = min(MAX_FILE_READS, MAX_TOTAL_PARTS - len(plan.tasks))
    if budget > 0:
        next_id = max((t.id for t in plan.tasks), default=0) + 1
        reads = _read_found_files(list(plan.tasks), outputs, next_id, budget, seen)
        if reads:
            trace.ok("orchestrator.read_files", f"Reading {len(reads)} file(s) the search found",
                     parts=[{"id": t.id, "file": t.file_name} for t in reads])
            plan.tasks.extend(reads)
            plan.rounds_executed = 2
            await run_batch(reads)

    # 4. Gather evidence for synthesis
    evidence_text, book = render_evidence(plan.tasks, outputs)
    searches = [o for o in outputs.values() if isinstance(o, SearchResult)]
    levels = [s.confidence for s in searches]
    # The best evidence any document search produced: one weak search in a multi-part question
    # must not throw away the parts that were found.
    # With no document search there is no evidence score: HIGH here only means "no not-found
    # fallback". The saved record says None instead of claiming high confidence.
    if not levels or ConfidenceLevel.HIGH in levels:
        confidence = ConfidenceLevel.HIGH
    elif ConfidenceLevel.FUZZY in levels:
        confidence = ConfidenceLevel.FUZZY
    else:
        confidence = ConfidenceLevel.LOW

    action_draft = None
    for o in outputs.values():
        if isinstance(o, dict) and o.get("status") == "ACTION_DRAFT_PENDING" and o.get("draft"):
            action_draft = o["draft"]

    scores: List[float] = []
    reranker_model: Optional[str] = None
    for s in searches:
        reranker_model = reranker_model or s.reranker_model
        if s.reranker_scores:
            scores.extend(float(x) for x in s.reranker_scores)
        elif s.top_score is not None:
            scores.append(float(s.top_score))

    routes = []
    for t in plan.tasks:
        if t.type.value not in routes:
            routes.append(t.type.value)
    evidence_record = {
        "chunk_ids": [c["chunk_id"] for c in book.evidence_chunks if c.get("chunk_id")],
        "scores": {c["chunk_id"]: c.get("score") for c in book.evidence_chunks if c.get("chunk_id")},
        "doc_ids": sorted({c["document_id"] for c in book.evidence_chunks if c.get("document_id")}),
        "queries": [t.query for t in plan.tasks if t.type in (PlanTaskType.INTERNAL_RAG, PlanTaskType.EXTERNAL_WEB)],
        "confidence": confidence.value if levels else None,
    }
    web_sources = [c["web"] for c in book.evidence_chunks if c.get("web")]
    if web_sources:
        evidence_record["web"] = web_sources
    failed = [t for t in plan.tasks if _tool_failed(t, outputs)]
    unavailable = list(dict.fromkeys(t.type.value for t in failed))
    sources_unavailable = bool(plan.tasks) and not action_draft and len(failed) == len(plan.tasks)

    return OrchestratorResponse(
        plan=plan,
        final_response=evidence_text,
        notes="\n\n".join(book.notes),
        citations=list(book.citation_map.values()) or list(dict.fromkeys(all_citations)),
        citation_map=book.citation_map,
        evidence_chunks=book.evidence_chunks,
        action_draft=action_draft,
        confidence=confidence,
        reranker_scores=scores,
        top_reranker_score=max(scores) if scores else None,
        reranker_model=reranker_model,
        route="+".join(routes),
        evidence_record=evidence_record,
        unavailable_routes=unavailable,
        sources_unavailable=sources_unavailable,
        leftover_queries=list(routed.leftover_queries),
    )
