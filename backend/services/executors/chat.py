"""DIRECT_CHAT: general knowledge, questions about Cortex or the conversation, and clarifications.
No lookup: it hands synthesis a short note on what Cortex can do for this user."""
from typing import Any, List

from backend.models.chat import PlanTask
from backend.services.executors.base import EvidenceBook, ExecutorContext


async def run(task: PlanTask, ctx: ExecutorContext) -> tuple[Any, List[str]]:
    if task.needs_clarification and task.clarification_question:
        return (
            "DIRECT_CHAT_CONTEXT:\n"
            f"Clarification Request: {task.clarification_question}\n"
            "Ask the user this clarification question directly and concisely."
        ), []
    from backend.services.executors.github import github_access_allowed
    from backend.services.integrations.google_drive_service import google_drive_service

    capabilities = ["- Search and cite internal company documents scoped to the user's department and clearance."]
    if google_drive_service.authorize_access(ctx.user)[0]:
        capabilities.append(
            "- List, search, and read text from Google Drive files (Google Docs, PDF, DOCX, Markdown, TXT). "
            "Images cannot be viewed, only linked."
        )
    if github_access_allowed(ctx.user)[0]:
        capabilities.append("- Inspect GitHub issues, pull requests, commits, and repository code.")
    capabilities.append("- Look up the user's leave balance, tickets, and profile, and draft Jira tickets for approval.")
    capabilities.append("- Remember personal preferences in the user's Memories.")
    return (
        "DIRECT_CHAT_CONTEXT:\n"
        "Cortex can do the following for this user:\n"
        + "\n".join(capabilities)
        + "\nAnswer the user's message naturally and briefly."
    ), []


def render(output: Any, book: EvidenceBook) -> str:
    return output if isinstance(output, str) else ""
