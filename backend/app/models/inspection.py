"""SQLAlchemy ORM model for produce quality inspections."""

import uuid
from datetime import datetime
from typing import TYPE_CHECKING, Any

from sqlalchemy import JSON, DateTime, Float, ForeignKey, String, Text, Uuid, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base

if TYPE_CHECKING:
    from app.models.batch import ProduceBatch


class Inspection(Base):
    """Stores manual or future AI/CV quality inspection records for a batch."""

    __tablename__ = "inspections"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    batch_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("produce_batches.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    inspector_type: Mapped[str] = mapped_column(
        String(50),
        default="MANUAL",
        server_default="MANUAL",
        nullable=False,
    )
    inspector_id: Mapped[str | None] = mapped_column(String(120), nullable=True)
    quality_grade: Mapped[str | None] = mapped_column(String(50), nullable=True)
    freshness_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    defect_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    image_uri: Mapped[str | None] = mapped_column(String(512), nullable=True)
    extra_metadata: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    inspected_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    batch: Mapped["ProduceBatch"] = relationship(back_populates="inspections")
