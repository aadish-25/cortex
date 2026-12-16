"""Executors: one module per route, all with the same `run()` / `render()` pair (see base.py).

The orchestrator looks a route up here and never imports an executor directly, so adding a route
means adding one module and one line below.
"""
from types import ModuleType
from typing import Any, Dict, List

from backend.models.chat import PlanTask, PlanTaskType
from backend.services.executors import action, admin, chat, drive, github, rag, sql, web
from backend.services.executors.base import EvidenceBook, ExecutorContext, render_status

EXECUTORS: Dict[PlanTaskType, ModuleType] = {
    PlanTaskType.INTERNAL_RAG: rag,
    PlanTaskType.EXTERNAL_WEB: web,
    PlanTaskType.DIRECT_CHAT: chat,
    PlanTaskType.STRUCTURED_LOOKUP: sql,
    PlanTaskType.ACTION_WORKFLOW: action,
    PlanTaskType.ADMIN_OPERATION: admin,
    PlanTaskType.GITHUB_SEARCH: github,
    PlanTaskType.DRIVE_SEARCH: drive,
}


async def run_part(task: PlanTask, ctx: ExecutorContext) -> tuple[Any, List[str]]:
    return await EXECUTORS[task.type].run(task, ctx)


def render_evidence(tasks: List[PlanTask], outputs: Dict[int, Any]) -> tuple[str, EvidenceBook]:
    """All parts' evidence in plan order, numbered for citations."""
    book = EvidenceBook()
    sections: List[str] = []
    for task in tasks:
        output = outputs.get(task.id)
        if output is None:
            continue
        text = EXECUTORS[task.type].render(output, book)
        if text:
            sections.append(text)
    return "\n\n".join(sections), book


__all__ = ["EXECUTORS", "EvidenceBook", "ExecutorContext", "render_evidence", "render_status", "run_part"]
