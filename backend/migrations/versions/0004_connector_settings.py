"""Connector settings saved from the admin Connectors page (secrets encrypted at rest).

Revision ID: 0004_connector_settings
Revises: 0003_message_route_evidence
Create Date: 2026-12-16
"""
from alembic import op
import sqlalchemy as sa

revision = "0004_connector_settings"
down_revision = "0003_message_route_evidence"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    if "connector_settings" in sa.inspect(bind).get_table_names():
        return
    op.create_table(
        "connector_settings",
        sa.Column("name", sa.String(), primary_key=True),
        sa.Column("enabled", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("settings_json", sa.Text(), nullable=False, server_default="{}"),
        sa.Column("secrets_encrypted", sa.Text(), nullable=True),
        sa.Column("updated_by", sa.Uuid(), nullable=True),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("connector_settings")
