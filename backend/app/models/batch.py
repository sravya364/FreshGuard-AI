"""SQLAlchemy ORM model for produce batches."""

import uuid
from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import CheckConstraint, DateTime, Float, String, Text, Uuid, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base

if TYPE_CHECKING:
    from app.models.batch_event import BatchEvent
    from app.models.inspection import Inspection


class ProduceBatch(Base):
    """Represents a tracked lot/batch of fresh produce entering the supply chain."""

    __tablename__ = "produce_batches"
    __table_args__ = (
        CheckConstraint("quantity_kg > 0", name="ck_produce_batches_quantity_positive"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    batch_code: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    produce_type: Mapped[str] = mapped_column(String(100), index=True, nullable=False)
    variety: Mapped[str | None] = mapped_column(String(100), nullable=True)
    origin_location: Mapped[str] = mapped_column(String(255), nullable=False)
    quantity_kg: Mapped[float] = mapped_column(Float, nullable=False)
    harvested_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    status: Mapped[str] = mapped_column(
        String(50),
        default="REGISTERED",
        server_default="REGISTERED",
        index=True,
        nullable=False,
    )
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    events: Mapped[list["BatchEvent"]] = relationship(
        back_populates="batch",
        cascade="all, delete-orphan",
        order_by="BatchEvent.occurred_at",
    )
    inspections: Mapped[list["Inspection"]] = relationship(
        back_populates="batch",
        cascade="all, delete-orphan",
        order_by="Inspection.inspected_at",
    )
