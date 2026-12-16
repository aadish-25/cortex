"""Route and evidence per message, so follow-ups can reuse what an earlier answer was built from.

`evidence` is server-side only (raw chunk ids, scores, the standalone query). It is never sent to
the browser; `citations` stays the public column.

Revision ID: 0003_message_route_evidence
Revises: 0002_user_response_styles
Create Date: 2026-12-15
"""
from alembic import op
import sqlalchemy as sa

revision = "0003_message_route_evidence"
down_revision = "0002_user_response_styles"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    existing = {c["name"] for c in sa.inspect(bind).get_columns("messages")}
    if "route" not in existing:
        op.add_column("messages", sa.Column("route", sa.String(), nullable=True))
    if "evidence" not in existing:
        op.add_column("messages", sa.Column("evidence", sa.Text(), nullable=True))


def downgrade() -> None:
    op.drop_column("messages", "evidence")
    op.drop_column("messages", "route")
