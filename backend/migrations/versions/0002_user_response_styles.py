"""Typed per-user response style (length, format, tone, notes) used to build the system prompt.

Revision ID: 0002_user_response_styles
Revises: 0001_baseline
Create Date: 2026-12-11
"""
from alembic import op
import sqlalchemy as sa

revision = "0002_user_response_styles"
down_revision = "0001_baseline"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    if sa.inspect(bind).has_table("user_response_styles"):
        return  # a fresh database already got it from the baseline's create_all
    op.create_table(
        "user_response_styles",
        sa.Column("user_id", sa.Uuid(), sa.ForeignKey("users.id"), primary_key=True),
        sa.Column("length", sa.String(), nullable=False, server_default="balanced"),
        sa.Column("format", sa.String(), nullable=False, server_default="auto"),
        sa.Column("tone", sa.String(), nullable=False, server_default="neutral"),
        sa.Column("notes", sa.JSON(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("user_response_styles")
