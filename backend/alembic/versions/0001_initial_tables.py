"""Create initial produce_batches, batch_events, and inspections tables.

Revision ID: 0001_initial_tables
Revises:
Create Date: 2026-11-30
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0001_initial_tables"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "produce_batches",
        sa.Column("id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("batch_code", sa.String(length=64), nullable=False),
        sa.Column("produce_type", sa.String(length=100), nullable=False),
        sa.Column("variety", sa.String(length=100), nullable=True),
        sa.Column("origin_location", sa.String(length=255), nullable=False),
        sa.Column("quantity_kg", sa.Float(), nullable=False),
        sa.Column("harvested_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column(
            "status",
            sa.String(length=50),
            server_default="REGISTERED",
            nullable=False,
        ),
        sa.Column("notes", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.CheckConstraint("quantity_kg > 0", name="ck_produce_batches_quantity_positive"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("batch_code"),
    )
    op.create_index("ix_produce_batches_batch_code", "produce_batches", ["batch_code"], unique=True)
    op.create_index(
        "ix_produce_batches_produce_type", "produce_batches", ["produce_type"], unique=False
    )
    op.create_index("ix_produce_batches_status", "produce_batches", ["status"], unique=False)

    op.create_table(
        "batch_events",
        sa.Column("id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("batch_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("event_type", sa.String(length=50), nullable=False),
        sa.Column("location", sa.String(length=255), nullable=True),
        sa.Column("actor", sa.String(length=120), nullable=True),
        sa.Column("details", sa.JSON(), nullable=True),
        sa.Column(
            "occurred_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(["batch_id"], ["produce_batches.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_batch_events_batch_id", "batch_events", ["batch_id"], unique=False)
    op.create_index("ix_batch_events_event_type", "batch_events", ["event_type"], unique=False)

    op.create_table(
        "inspections",
        sa.Column("id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("batch_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column(
            "inspector_type",
            sa.String(length=50),
            server_default="MANUAL",
            nullable=False,
        ),
        sa.Column("inspector_id", sa.String(length=120), nullable=True),
        sa.Column("quality_grade", sa.String(length=50), nullable=True),
        sa.Column("freshness_score", sa.Float(), nullable=True),
        sa.Column("defect_notes", sa.Text(), nullable=True),
        sa.Column("image_uri", sa.String(length=512), nullable=True),
        sa.Column("extra_metadata", sa.JSON(), nullable=True),
        sa.Column(
            "inspected_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(["batch_id"], ["produce_batches.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_inspections_batch_id", "inspections", ["batch_id"], unique=False)


def downgrade() -> None:
    op.drop_index("ix_inspections_batch_id", table_name="inspections")
    op.drop_table("inspections")

    op.drop_index("ix_batch_events_event_type", table_name="batch_events")
    op.drop_index("ix_batch_events_batch_id", table_name="batch_events")
    op.drop_table("batch_events")

    op.drop_index("ix_produce_batches_status", table_name="produce_batches")
    op.drop_index("ix_produce_batches_produce_type", table_name="produce_batches")
    op.drop_index("ix_produce_batches_batch_code", table_name="produce_batches")
    op.drop_table("produce_batches")
