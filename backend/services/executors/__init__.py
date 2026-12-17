"""Executors: one module per route, all with the same `run()` / `render()` pair (see base.py).

The orchestrator looks a route up here and never imports an executor directly, so adding a route
means adding one module and one line below.
"""
import re
from types import ModuleType
from typing import Any, Dict, List, Optional, Set

from backend.models.chat import PlanTask, PlanTaskType
from backend.services.executors import action, admin, drive, general_knowledge, github, rag, sql, web
from backend.services.executors.base import Connector, CortexNote, EvidenceBook, ExecutorContext, render_status

EXECUTORS: Dict[PlanTaskType, ModuleType] = {
    PlanTaskType.INTERNAL_RAG: rag,
    PlanTaskType.EXTERNAL_WEB: web,
    PlanTaskType.GENERAL_KNOWLEDGE: general_knowledge,
    PlanTaskType.STRUCTURED_LOOKUP: sql,
    PlanTaskType.ACTION_WORKFLOW: action,
    PlanTaskType.ADMIN_OPERATION: admin,
    PlanTaskType.GITHUB_SEARCH: github,
    PlanTaskType.DRIVE_SEARCH: drive,
}


# Every connector an executor declares (executor modules list theirs in `CONNECTORS`). Adding a
# connector needs no router prompt edit: the prompt and the chat box's @ menu are built from this.
CONNECTORS: Dict[str, Connector] = {
    c.name: c for module in EXECUTORS.values() for c in getattr(module, "CONNECTORS", ())
}


def connector_for(task: PlanTask) -> Optional[Connector]:
    """The connector whose work this part is, or None for Cortex's own routes."""
    return next((c for c in CONNECTORS.values() if c.claims(task)), None)


def named_in_message(message: str) -> Set[str]:
    """Connectors the message names: the word itself ("check drive") or a mention ("@drive")."""
    text = message or ""
    return {
        name for name in CONNECTORS
        if re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", text, re.IGNORECASE)
    }


def is_enabled(c: Connector) -> bool:
    """An admin can switch a connector off on the Connectors page; it is on until then."""
    from backend.services.integrations.connector_store import connector_store
    return connector_store.is_enabled(c.name)


def mentioned_connectors(message: str) -> Set[str]:
    """Connectors the turn may use: the ones the current message names (word or @mention), unless
    an admin switched them off. Only the current message counts, never the history."""
    return {name for name in named_in_message(message) if is_enabled(CONNECTORS[name])}


def available_connectors(user: Any) -> List[Dict[str, Any]]:
    """What the chat box may offer this user as @mentions: set up, and allowed for them."""
    out: List[Dict[str, Any]] = []
    for c in CONNECTORS.values():
        try:
            configured = bool(c.is_configured())
        except Exception:
            configured = False
        enabled = is_enabled(c)
        allowed = bool(c.access(user)[0]) if configured and enabled else False
        out.append({"name": c.name, "label": c.label, "configured": configured, "enabled": enabled,
                    "available": configured and enabled and allowed})
    return out


def connector_facts(user: Any) -> List[str]:
    """Each available connector's own facts for this user (see Connector.facts)."""
    out: List[str] = []
    for c in CONNECTORS.values():
        if c.facts is None:
            continue
        try:
            if not (is_enabled(c) and c.is_configured() and c.access(user)[0]):
                continue
            text = (c.facts(user) or "").strip()
        except Exception:
            continue
        if text:
            out.append(f"{c.label} (@{c.name}): {text}")
    return out


async def run_part(task: PlanTask, ctx: ExecutorContext) -> tuple[Any, List[str]]:
    return await EXECUTORS[task.type].run(task, ctx)


def render_evidence(tasks: List[PlanTask], outputs: Dict[int, Any]) -> tuple[str, EvidenceBook]:
    """All parts' evidence in plan order, numbered for citations.

    Returns the found content (for <retrieved_context>). Cortex's own notes (a render() that returns
    a CortexNote, or calls book.note) are collected in book.notes, for <cortex_notes>.
    """
    book = EvidenceBook()
    sections: List[str] = []
    for task in tasks:
        output = outputs.get(task.id)
        if output is None:
            continue
        text = EXECUTORS[task.type].render(output, book)
        if isinstance(text, CortexNote):
            book.note(text)
        elif text:
            sections.append(text)
    return "\n\n".join(sections), book


__all__ = [
    "CONNECTORS", "EXECUTORS", "Connector", "CortexNote", "EvidenceBook", "ExecutorContext", "available_connectors",
    "connector_facts", "connector_for", "mentioned_connectors", "named_in_message", "render_evidence", "render_status", "run_part",
]
