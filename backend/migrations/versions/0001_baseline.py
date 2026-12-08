"""Baseline schema: every SQLModel table plus the fixes init_db used to apply on each startup.

Safe on both a fresh database and one created by the old init_db(): tables are created with
checkfirst, and every column/index/enum change is idempotent (IF NOT EXISTS).

Revision ID: 0001_baseline
Revises:
Create Date: 2026-12-08
"""
from alembic import op
import sqlalchemy as sa
from sqlmodel import SQLModel

import backend.models  # noqa: F401

revision = "0001_baseline"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    SQLModel.metadata.create_all(bind=bind, checkfirst=True)

    if bind.dialect.name != "postgresql":
        return

    # Columns added after the first schema version (previously ALTERed at every startup)
    op.execute("ALTER TABLE conversations ADD COLUMN IF NOT EXISTS summary TEXT")
    op.execute("ALTER TABLE conversations ADD COLUMN IF NOT EXISTS summarized_until_at TIMESTAMPTZ")
    op.execute("ALTER TABLE documents ADD COLUMN IF NOT EXISTS storage_path TEXT")
    op.execute("ALTER TABLE messages ADD COLUMN IF NOT EXISTS is_complete BOOLEAN NOT NULL DEFAULT TRUE")
    op.execute("ALTER TABLE messages ADD COLUMN IF NOT EXISTS latency_ms DOUBLE PRECISION")
    op.execute("ALTER TABLE users ADD COLUMN IF NOT EXISTS is_rejected BOOLEAN NOT NULL DEFAULT FALSE")

    # One feedback row per (message, user), then enforce it
    op.execute(
        """
        DELETE FROM message_feedback a USING message_feedback b
        WHERE a.message_id = b.message_id AND a.user_id = b.user_id
          AND (a.created_at < b.created_at OR (a.created_at = b.created_at AND a.id::text < b.id::text))
        """
    )
    op.execute("CREATE UNIQUE INDEX IF NOT EXISTS uq_message_feedback_user ON message_feedback (message_id, user_id)")
    op.execute("CREATE UNIQUE INDEX IF NOT EXISTS uq_tickets_jira_key ON tickets (jira_key) WHERE jira_key IS NOT NULL")

    # Scrub legacy audit rows that stored login identifiers or usernames in free text
    op.execute("UPDATE audit_logs SET details = 'Invalid credentials supplied' WHERE details LIKE 'Failed login attempt for identifier:%'")
    op.execute("UPDATE audit_logs SET details = 'User account created; identifiers redacted' WHERE details LIKE 'Admin created user:%'")
    op.execute("UPDATE audit_logs SET details = 'User account updated; identifiers redacted' WHERE details LIKE 'Admin updated user %'")
    op.execute("UPDATE audit_logs SET details = 'User sessions revoked; identifiers redacted' WHERE details LIKE 'Admin % revoked sessions for user %'")

    # Enum values cannot be added inside a transaction on older Postgres versions
    from backend.models.enums import FeedbackCategory

    with op.get_context().autocommit_block():
        for cat in FeedbackCategory:
            op.execute(sa.text(f"ALTER TYPE feedbackcategory ADD VALUE IF NOT EXISTS '{cat.value}'"))


def downgrade() -> None:
    # The baseline is the starting point; there is nothing earlier to return to.
    pass
