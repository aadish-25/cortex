from datetime import datetime, timezone
from enum import Enum
from typing import Any, ClassVar, Dict, List, Optional
import uuid
from pydantic import BaseModel
from sqlmodel import Field, SQLModel
from sqlalchemy import Column, DateTime, Index, UniqueConstraint

from backend.models.enums import FeedbackCategory


# ==========================================
# Database Table Models (SQLModel)
# ==========================================

class Conversation(SQLModel, table=True):
    __tablename__: ClassVar[str] = "conversations"
    # Sidebar: a user's conversations, newest first (migration 0005)
    __table_args__ = (Index("ix_conversations_user_updated", "user_id", "updated_at"),)

    id: uuid.UUID = Field(default_factory=uuid.uuid4, primary_key=True)
    user_id: uuid.UUID = Field(foreign_key="users.id", index=True)
    title: str = Field(default="New Conversation")
    summary: Optional[str] = Field(default=None, nullable=True, description="Cached executive context summary of older compacted turns")
    summarized_until_at: Optional[datetime] = Field(
        default=None,
        sa_column=Column(DateTime(timezone=True), nullable=True),
        description="Watermark timestamp of the latest message folded into `summary`",
    )
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class Message(SQLModel, table=True):
    __tablename__: ClassVar[str] = "messages"
    # Paging a conversation in time order, and walking a branch up its parent links (migration 0005)
    __table_args__ = (
        Index("ix_messages_conversation_created", "conversation_id", "created_at", "id"),
        Index("ix_messages_parent_message_id", "parent_message_id"),
    )

    id: uuid.UUID = Field(default_factory=uuid.uuid4, primary_key=True)
    conversation_id: uuid.UUID = Field(foreign_key="conversations.id", index=True)
    sender: str = Field(description="'user' or 'assistant'")
    content: str
    citations: Optional[str] = Field(default=None, description="JSON array of inline citations [Doc, page]")
    parent_message_id: Optional[uuid.UUID] = Field(
        default=None,
        foreign_key="messages.id",
        nullable=True,
        description="Linked parent for regenerated variants",
    )
    variant_index: int = Field(default=1, description="Variant version number, e.g. 1, 2")
    is_complete: bool = Field(default=True, description="False when generation was interrupted and the saved answer is partial")
    latency_ms: Optional[float] = Field(default=None, nullable=True, description="End-to-end backend response generation time in milliseconds")
    route: Optional[str] = Field(default=None, nullable=True, description="Assistant only: the route(s) the answer came from, e.g. 'INTERNAL_RAG'")
    evidence: Optional[str] = Field(default=None, nullable=True, description="Assistant only, server-side: JSON of chunk ids, scores and the standalone query. Never sent to the browser.")
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class MessageFeedback(SQLModel, table=True):
    __tablename__: ClassVar[str] = "message_feedback"
    __table_args__ = (UniqueConstraint("message_id", "user_id", name="uq_message_feedback_user"),)

    id: uuid.UUID = Field(default_factory=uuid.uuid4, primary_key=True)
    message_id: uuid.UUID = Field(foreign_key="messages.id", index=True)
    user_id: uuid.UUID = Field(foreign_key="users.id", index=True)
    is_thumbs_up: bool
    category: Optional[FeedbackCategory] = Field(default=None)
    comment: Optional[str] = Field(default=None)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


# ==========================================
# Conversation, routing and plan models (Pydantic)
# ==========================================

class ChatRole(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


class ChatMessage(BaseModel):
    role: ChatRole
    content: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    # Assistant turns only: which route answered and what evidence it used (see Message.evidence).
    message_id: Optional[uuid.UUID] = None
    route: Optional[str] = None
    evidence: Optional[Dict[str, Any]] = None


class PlanTaskType(str, Enum):
    INTERNAL_RAG = "INTERNAL_RAG"          # Qdrant 3D RBAC knowledge search
    EXTERNAL_WEB = "EXTERNAL_WEB"          # Sanitized external search
    STRUCTURED_LOOKUP = "STRUCTURED_LOOKUP"# Parameterized SQL queries (Phase 4)
    ACTION_WORKFLOW = "ACTION_WORKFLOW"    # HITL Jira ticketing (Phase 4)
    GITHUB_SEARCH = "GITHUB_SEARCH"        # Read-only code, PRs, issues (Phase 6)
    DRIVE_SEARCH = "DRIVE_SEARCH"          # Read-only Shared Drive & Docs (Phase 6)
    ADMIN_OPERATION = "ADMIN_OPERATION"    # Privileged operational inspection/reindex tools
    GENERAL_KNOWLEDGE = "GENERAL_KNOWLEDGE"  # No lookup: general knowledge, small talk, clarifications


class ToolAction(str, Enum):
    """Typed sub-actions the router emits so executors don't re-parse the query."""
    NONE = "none"
    DRIVE_LIST = "drive_list"
    DRIVE_SEARCH = "drive_search"
    DRIVE_READ_FILE = "drive_read_file"
    GITHUB_LIST_ISSUES = "github_list_issues"
    GITHUB_GET_ISSUE = "github_get_issue"
    GITHUB_ISSUES_WITH_FILES = "github_issues_with_files"
    GITHUB_LIST_PRS = "github_list_prs"
    GITHUB_SEARCH_CODE = "github_search_code"
    GITHUB_READ_FILE = "github_read_file"
    GITHUB_COMMIT_HISTORY = "github_commit_history"
    GITHUB_ISSUE_COMMENTS = "github_issue_comments"
    GITHUB_PR_DIFF = "github_pr_diff"
    GITHUB_WORKFLOW_STATUS = "github_workflow_status"
    JIRA_GET_ISSUE = "jira_get_issue"
    JIRA_LIST_PROJECTS = "jira_list_projects"
    JIRA_SEARCH_ISSUES = "jira_search_issues"
    JIRA_CREATE_ISSUE = "jira_create_issue"
    JIRA_ADD_COMMENT = "jira_add_comment"
    JIRA_TRANSITION_ISSUE = "jira_transition_issue"
    SQL_MY_TICKETS = "sql_my_tickets"
    SQL_TICKET_STATUS = "sql_ticket_status"
    SQL_LEAVE_BALANCE = "sql_leave_balance"
    SQL_DEPARTMENT_HEAD = "sql_department_head"
    SQL_PROFILE = "sql_profile"
    ADMIN_HEALTH = "admin_health"
    ADMIN_AUDIT_LOGS = "admin_audit_logs"
    ADMIN_DOC_STATUS = "admin_doc_status"
    ADMIN_REINDEX = "admin_reindex"


class UpstreamContext(BaseModel):
    """Typed entities and summaries from the parts a dependent part relies on."""
    issue_numbers: List[int] = Field(default_factory=list)
    pr_numbers: List[int] = Field(default_factory=list)
    file_paths: List[str] = Field(default_factory=list)
    drive_file_ids: List[str] = Field(default_factory=list)
    drive_file_names: List[str] = Field(default_factory=list)
    summaries: List[str] = Field(default_factory=list)
    raw_tasks: Dict[int, Any] = Field(default_factory=dict)


class PlanTask(BaseModel):
    id: int
    type: PlanTaskType
    query: str
    tool_action: Optional[ToolAction] = None
    depends_on: List[int] = Field(default_factory=list)
    # The user asked for depth ("explain in detail"): a document search returns more chunks.
    detail: bool = False
    # Typed arguments emitted by the router so executors never re-parse `query` with regex
    issue_number: Optional[int] = None
    pr_number: Optional[int] = None
    file_path: Optional[str] = None
    file_name: Optional[str] = None
    jira_key: Optional[str] = None
    ticket_id: Optional[str] = None
    department: Optional[str] = None
    status: str = "PENDING"
    output: Optional[Any] = None
    citations: List[str] = Field(default_factory=list)


class ExecutionPlan(BaseModel):
    tasks: List[PlanTask]
    original_query: str
    rounds_executed: int = 1
    reflection_notes: List[str] = Field(default_factory=list)
