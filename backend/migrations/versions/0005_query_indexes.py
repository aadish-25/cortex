"""Indexes for the chat, sidebar, memory and document queries (DB query audit, 2026-12-17).

- messages(conversation_id, created_at, id): paging a conversation, history reads
- messages(parent_message_id): the recursive branch walk and sibling-variant lookups
- conversations(user_id, updated_at): the sidebar list
- user_memories(user_id, status, updated_at): the memory list each chat turn reads
- documents(filename, department, version): version lookups on upload and the documents page

IF NOT EXISTS: the baseline migration creates every model index on a fresh database, so these
may already be there.

Revision ID: 0005_query_indexes
Revises: 0004_connector_settings
Create Date: 2026-12-17
"""
from alembic import op

revision = "0005_query_indexes"
down_revision = "0004_connector_settings"
branch_labels = None
depends_on = None

_INDEXES = (
    ("ix_messages_conversation_created", "messages", "conversation_id, created_at, id"),
    ("ix_messages_parent_message_id", "messages", "parent_message_id"),
    ("ix_conversations_user_updated", "conversations", "user_id, updated_at"),
    ("ix_user_memories_user_status_updated", "user_memories", "user_id, status, updated_at"),
    ("ix_documents_filename_department_version", "documents", "filename, department, version"),
)


def upgrade() -> None:
    for name, table, columns in _INDEXES:
        op.execute(f"CREATE INDEX IF NOT EXISTS {name} ON {table} ({columns})")


def downgrade() -> None:
    for name, _table, _columns in reversed(_INDEXES):
        op.execute(f"DROP INDEX IF EXISTS {name}")
