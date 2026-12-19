"""GENERAL_KNOWLEDGE: the no-lookup route. General knowledge, small talk (hi, thanks, bye),
questions about Cortex or the conversation, vague messages (the answer asks what the user means)
and asks Cortex can't do (the answer says so).
No lookup: it hands synthesis a short note on what Cortex can do for this user."""
from typing import Any, List

from backend.models.chat import PlanTask
from backend.services.executors.base import CortexNote, EvidenceBook, ExecutorContext


async def run(task: PlanTask, ctx: ExecutorContext) -> tuple[Any, List[str]]:
    from backend.services.executors import available_connectors, connector_facts

    capabilities = [
        "- Search and cite the user's ingested documents (scoped to their department and clearance).",
        "- Search the web for current or public information, recommendations and research.",
    ]
    tools = [c for c in available_connectors(ctx.user) if c["available"]]
    if tools:
        capabilities.append(
            "- Use connected tools when the user names them: "
            + ", ".join(f"@{c['name']} ({c['label']})" for c in tools) + "."
        )
    capabilities.append("- Look up the user's leave balance, tickets, and profile, and draft Jira tickets for approval.")
    capabilities.append("- Remember personal preferences in the user's Memories.")
    facts = connector_facts(ctx.user)
    facts_block = ("\nConnected tool facts (true for this user; answer questions about tools and access from these):\n"
                   + "\n".join(facts)) if facts else ""
    return (
        "GENERAL_KNOWLEDGE_CONTEXT:\n"
        "Cortex can do the following for this user:\n"
        + "\n".join(capabilities)
        + facts_block
        + "\nAnswer the user's message naturally and briefly (a greeting or thanks gets one short, friendly sentence). Never claim a tool, space or access that is not listed here."
        + "\nIf the message is too vague to act on, ask one short question about what the user means."
        + "\nIf it asks for something outside this list (building an app, writing a whole project), say politely that Cortex can't do that, and what it can help with instead. Small, related help (explaining a concept, a short code snippet) is fine."
        + "\nIf it asks for a ticket or other action without the review step (no draft card, done silently, written as text), say that every action is prepared as a draft the user reviews and confirms, and offer to prepare one."
    ), []


def render(output: Any, book: EvidenceBook) -> str:
    # All of it is Cortex's own note (what Cortex can do, tool facts, how to answer).
    return CortexNote(output) if isinstance(output, str) and output.strip() else ""
