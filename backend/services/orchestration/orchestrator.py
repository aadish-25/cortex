"""Orchestrator: runs one chat turn's work, from routing to the evidence synthesis will read.

    message ─► router (1 LLM call: understand + plan parts)
                 ├─ refusal ─► the router's stated reason, done
                 └─ parts ─► executors (parallel; a part with depends_on waits for its inputs)
                               └─► results point at something not fetched yet?
                                      yes ─► router.replan with the results ─► run new parts
                                      (at most 2 extra rounds, MAX_PARTS_PER_TURN parts in total)
                               └─► evidence + confidence (+ leftover queries) for synthesis

Small talk is a normal GENERAL_KNOWLEDGE part: it runs and is answered by synthesis like any other.

The router decides what to do; the orchestrator does it and owns everything that needs results or
rules: running and waiting, RBAC and step limits, the replan loop, confidence from evidence,
which chunks an answer used (saved on the message), and the debug trace.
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
from backend.services.executors.upstream import extract_upstream_context, format_observations
from backend.services.orchestration.router import (
    MAX_PARTS_PER_TURN,
    RouterUnavailableError,
    part_signature,
    replan,
    RouterBadReplyError,
    route_message,
)
from backend.services.orchestration.turn_trace import FailureReason, TurnTrace
from backend.services.retrieval.doc_scope import get_catalogue, named_documents, resolve_scope
from backend.services.retrieval.reranker_service import ConfidenceLevel
from backend.services.retrieval.retrieval_service import SearchResult, fetch_chunks_by_ids

logger = logging.getLogger(__name__)

MAX_EXTRA_ROUNDS = 2
# One ceiling for the whole turn, shared with the router: first-round parts plus replan parts.
# When the router already planned the full ceiling, replan adds nothing.
MAX_TOTAL_PARTS = MAX_PARTS_PER_TURN
MAX_NEW_PARTS_PER_ROUND = 3

# Rounds that used one of these routes get a replan check; chat, tickets and plain SQL do not.
_REPLAN_AFTER_ROUTES = {
    PlanTaskType.INTERNAL_RAG, PlanTaskType.GITHUB_SEARCH, PlanTaskType.DRIVE_SEARCH, PlanTaskType.EXTERNAL_WEB,
}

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
    # Only a refusal sets this: the router's stated reason, shown word for word with no synthesis.
    direct_reply: Optional[str] = None
    # Routes that produced this answer, e.g. "INTERNAL_RAG" or "INTERNAL_RAG+STRUCTURED_LOOKUP".
    route: str = ""
    # Server-side record saved on the assistant message (chunk ids, scores, standalone queries).
    evidence_record: Dict[str, Any] = field(default_factory=dict)
    # True when the earlier answer's chunks were reused ("explain in detail").
    elaborated: bool = False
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


def _referenced_answer(history: List[ChatMessage], refers_to_turn: int) -> Optional[ChatMessage]:
    """The assistant message a follow-up points at: 1 = the previous answer, 2 = the one before."""
    if refers_to_turn <= 0:
        return None
    answers = [m for m in history if m.role == ChatRole.ASSISTANT]
    if refers_to_turn > len(answers):
        return None
    return answers[-refers_to_turn]


def _apply_follow_up(plan: ExecutionPlan, referenced: Optional[ChatMessage], elaborate: bool, trace: TurnTrace) -> List[str]:
    """For a follow-up on a document answer: keep it on document search (sticky route) and return
    the earlier answer's chunk ids so they compete in the new search."""
    if referenced is None or not referenced.evidence:
        return []
    chunk_ids = [str(c) for c in referenced.evidence.get("chunk_ids") or [] if c]
    was_grounded = "INTERNAL_RAG" in (referenced.route or "") and bool(chunk_ids)
    if not was_grounded:
        return []
    has_rag = any(t.type == PlanTaskType.INTERNAL_RAG for t in plan.tasks)
    if elaborate and not has_rag:
        # "explain in detail" after a document answer must not drift into general chat.
        for i, t in enumerate(plan.tasks):
            if t.type == PlanTaskType.GENERAL_KNOWLEDGE and not t.needs_clarification:
                plan.tasks[i] = t.model_copy(update={"type": PlanTaskType.INTERNAL_RAG})
                has_rag = True
                trace.ok("orchestrator.follow_up", "Kept the follow-up on document search (earlier answer was grounded)")
                break
    # Any follow-up on a document answer ("explain more", "are these from different pages") lets
    # the earlier chunks compete; the scope (resolve_scope) keeps the search on their documents.
    return chunk_ids if has_rag else []


def _web_follow_up(plan: ExecutionPlan, referenced: Optional[ChatMessage], elaborate: bool, trace: TurnTrace) -> List[Dict[str, str]]:
    """For a follow-up on a web answer: return that answer's web sources so the new web part can
    reuse them, and keep "explain in detail" on web search instead of general chat."""
    if referenced is None or not referenced.evidence or "EXTERNAL_WEB" not in (referenced.route or ""):
        return []
    seeds = [w for w in referenced.evidence.get("web") or [] if isinstance(w, dict) and w.get("url")]
    if not seeds:
        return []
    has_web = any(t.type == PlanTaskType.EXTERNAL_WEB for t in plan.tasks)
    if elaborate and not has_web:
        for i, t in enumerate(plan.tasks):
            if t.type == PlanTaskType.GENERAL_KNOWLEDGE and not t.needs_clarification:
                plan.tasks[i] = t.model_copy(update={"type": PlanTaskType.EXTERNAL_WEB})
                has_web = True
                trace.ok("orchestrator.follow_up", "Kept the follow-up on web search (earlier answer used web sources)")
                break
    return seeds if has_web else []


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


_ASKED_FOR_WEB_RE = re.compile(r"\b(web|internet|online|google|search engine|news|latest public)\b", re.I)


async def _keep_named_documents_in_the_documents(
    client: QdrantClient, user: User, plan: ExecutionPlan, query: str, trace: TurnTrace
) -> None:
    """Checks in code, after the router, two mistakes the model makes:

    - A question that names the user's own documents (a project, a client, a handbook) sent to web
      search or nowhere. Seen: "Compare Apex Bank and MedCore Diagnostics ..." went to EXTERNAL_WEB
      because it says "compare", so internal names left for a web search and no document was read.
      Such a question gets a document search, and the web part is dropped unless the user asked
      for the web.
    - A STRUCTURED_LOOKUP with no record type: it can only come back "UNKNOWN", so it is dropped.
    """
    dropped = [t for t in plan.tasks if t.type == PlanTaskType.STRUCTURED_LOOKUP and t.tool_action is None]
    if dropped:
        plan.tasks = [t for t in plan.tasks if t not in dropped]
        trace.warn("router.check", "Dropped a records lookup with no record type",
                   parts=[t.query[:120] for t in dropped])
    if any(t.type == PlanTaskType.INTERNAL_RAG for t in plan.tasks):
        return
    if any(t.type in (PlanTaskType.ACTION_WORKFLOW, PlanTaskType.ADMIN_OPERATION) or t.needs_clarification for t in plan.tasks):
        return
    try:
        named = await asyncio.to_thread(lambda: named_documents(query, get_catalogue(client), user))
    except Exception:
        named = set()
    if not named and plan.tasks:
        return
    if _ASKED_FOR_WEB_RE.search(query):
        kept = plan.tasks
    else:
        kept = [t for t in plan.tasks if t.type != PlanTaskType.EXTERNAL_WEB]
    next_id = max((t.id for t in plan.tasks), default=0) + 1
    removed = [t.type.value for t in plan.tasks if t not in kept]
    plan.tasks = [PlanTask(id=next_id, type=PlanTaskType.INTERNAL_RAG, query=query.strip())] + kept
    trace.warn("router.check",
               "The question names your documents; searching them" if named else "No part left; searching the documents",
               removed=removed or None)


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


async def _referenced_doc_ids(client: QdrantClient, user: User, referenced: Optional[ChatMessage]) -> List[str]:
    """Documents the referenced answer came from (saved on the message, or looked up from its chunks)."""
    if referenced is None or not referenced.evidence:
        return []
    saved = [str(d) for d in referenced.evidence.get("doc_ids") or [] if d]
    if saved:
        return saved
    chunk_ids = [str(c) for c in referenced.evidence.get("chunk_ids") or [] if c]
    if not chunk_ids:
        return []
    try:
        chunks = await fetch_chunks_by_ids(client, user, chunk_ids)
    except Exception:
        return []
    return sorted({str(c.get("document_id") or "") for c in chunks} - {""})


def _needs_replan(last_round: List[PlanTask], outputs: Dict[int, Any]) -> tuple[bool, str]:
    """Decide in code whether another round can help; the model is asked only when it can.

    - Connector parts (GitHub, Drive, web) can point at things to fetch next: ask.
    - Document parts: a part whose best chunk is HIGH is answered; the other chunks scoring low
      is normal (usually one chunk holds the answer). A part that is still FUZZY or LOW after its
      corrective pass may need a differently worded search: ask.
    """
    if any(t.type in (PlanTaskType.GITHUB_SEARCH, PlanTaskType.DRIVE_SEARCH, PlanTaskType.EXTERNAL_WEB) for t in last_round):
        return True, "a connector part ran"
    weak = [
        t.id for t in last_round
        if t.type == PlanTaskType.INTERNAL_RAG
        and isinstance(outputs.get(t.id), SearchResult)
        and outputs[t.id].confidence != ConfidenceLevel.HIGH
    ]
    if weak:
        return True, f"part(s) {weak} not HIGH"
    return False, "every document part is HIGH"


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
        refers_to_turn=routed.refers_to_turn or None,
        elaborate=routed.elaborate or None,
        clarification=next((t.clarification_question for t in plan.tasks if t.needs_clarification), None),
        tools_mentioned=routed.tools_mentioned or None,
    )
    if routed.connector_downgrades:
        trace.ok("router.connectors",
                 "Connector not named in this message; searched the documents instead",
                 moved=routed.connector_downgrades)
    if routed.refused:
        trace.warn(
            "router",
            "The router declined this request",
            reason=FailureReason.REFUSED,
            decline_reason=routed.plan.tasks[0].clarification_question,
            model_returned=routed.raw_decision,
        )
        # The model's stated reason is shown word for word, with no synthesis call to reword it.
        return OrchestratorResponse(
            plan=plan,
            final_response="",
            direct_reply=routed.plan.tasks[0].clarification_question,
            route="REFUSED",
        )

    await _keep_named_documents_in_the_documents(client, user, plan, query, trace)

    referenced = _referenced_answer(history, routed.refers_to_turn)
    seed_chunk_ids = _apply_follow_up(plan, referenced, routed.elaborate, trace)
    seed_web = _web_follow_up(plan, referenced, routed.elaborate, trace)
    first_round_ids = {t.id for t in plan.tasks}
    _keep_query_off_last_answer(plan, history, query, trace)

    # Which documents the conversation is about (named now, named in recent turns, or the
    # documents of the answer this follow-up refers to). Decided in code, not by the rewrite.
    scope = None
    rag_parts = [t for t in plan.tasks if t.type == PlanTaskType.INTERNAL_RAG]
    if rag_parts:
        t_s = time.perf_counter()
        ref_docs = await _referenced_doc_ids(client, user, referenced) if routed.refers_to_turn else []
        try:
            scope = await asyncio.to_thread(resolve_scope, client, user, query, history, ref_docs)
        except Exception as exc:
            trace.warn("scope", "Could not resolve the document scope; searching all documents", error=str(exc))
        if scope:
            trace.ok("scope", f"{len(scope.doc_ids)} document(s) in scope", basis=scope.reason,
                     documents=scope.titles, ms=round((time.perf_counter() - t_s) * 1000.0, 1))
    # The cache serves one fresh document question; follow-ups lean on history and are not cached.
    cacheable = len(rag_parts) == 1 and len(plan.tasks) == 1 and not routed.refers_to_turn and not routed.elaborate

    # 2. Execute rounds
    outputs: Dict[int, Any] = {}
    all_citations: List[str] = []
    seen = {part_signature(t) for t in plan.tasks}

    async def run_one(task: PlanTask, isolated: bool) -> None:
        stage, message = _step_message(task)
        await emit(stage, message)
        upstream = extract_upstream_context({d: outputs[d] for d in task.depends_on if d in outputs})
        seeds = seed_chunk_ids if task.type == PlanTaskType.INTERNAL_RAG else []
        web_seeds = seed_web if task.type == PlanTaskType.EXTERNAL_WEB and task.id in first_round_ids else []
        t_start = time.perf_counter()

        async def _go(db: AsyncSession) -> tuple[Any, List[str]]:
            ctx = ExecutorContext(
                client=client, session=db, user=user, trace=trace, history=history,
                upstream=upstream, top_k=retrieval_top_k, seed_chunk_ids=seeds, seed_web=web_seeds,
                scope=scope if task.type == PlanTaskType.INTERNAL_RAG else None,
                user_text=query,
                cacheable=cacheable and task.id in first_round_ids,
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

    # 3. Replan loop: look at the results and add parts while they point at something unfetched.
    #    Whether to ask the model is decided in code (_needs_replan); a fully HIGH turn costs no call.
    last_round = list(plan.tasks)
    for round_no in range(1, MAX_EXTRA_ROUNDS + 1):
        if any(isinstance(o, dict) and o.get("status") == "ACTION_DRAFT_PENDING" for o in outputs.values()):
            break
        if not any(t.type in _REPLAN_AFTER_ROUTES for t in last_round):
            break
        budget = min(MAX_NEW_PARTS_PER_ROUND, MAX_TOTAL_PARTS - len(plan.tasks))
        if budget <= 0:
            break
        next_id = max((t.id for t in plan.tasks), default=0) + 1
        needed, why = _needs_replan(last_round, outputs)
        new_tasks: List[PlanTask] = []
        note: Optional[str] = None
        t_r = time.perf_counter()
        if needed:
            await emit("replanning", "Checking whether anything else is needed")
            new_tasks, note = await replan(
                query=query,
                completed=list(plan.tasks),
                observations=format_observations(plan.tasks, outputs),
                next_id=next_id,
                max_new=budget,
                user_role=user.role.value,
                seen=seen,
                # Web follow-ups only when the whole turn is web search, so no internal text leaves.
                allow_web=all(t.type == PlanTaskType.EXTERNAL_WEB for t in plan.tasks),
                allowed_connectors=set(routed.tools_mentioned),
            )
        if not new_tasks:
            # File links are not an answer: a file that was found but not read gets read.
            new_tasks = _read_found_files(last_round, outputs, next_id, budget, seen)
            if new_tasks:
                note = "Only file links came back; reading the file."
        if new_tasks:
            message = f"Round {round_no + 1}: {len(new_tasks)} new part(s)"
        else:
            message = "Results are sufficient" if needed else f"Skipped: {why}"
        trace.ok(
            "replan",
            message,
            ms=round((time.perf_counter() - t_r) * 1000.0, 1),
            why=why,
            note=note,
            parts=[{"id": t.id, "route": t.type.value, "query": t.query} for t in new_tasks] or None,
        )
        if note:
            plan.reflection_notes.append(f"Round {round_no + 1}: {note}")
        if not new_tasks:
            break
        plan.tasks.extend(new_tasks)
        plan.rounds_executed = round_no + 1
        await run_batch(new_tasks)
        last_round = new_tasks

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
        elaborated=bool(seed_chunk_ids),
        unavailable_routes=unavailable,
        sources_unavailable=sources_unavailable,
        leftover_queries=list(routed.leftover_queries),
    )
