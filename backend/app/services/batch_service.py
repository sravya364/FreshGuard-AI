"""Business logic for produce batch registration and queries."""

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.models.batch import ProduceBatch
from app.models.batch_event import BatchEvent
from app.schemas.batch import ProduceBatchCreate


class DuplicateBatchCodeError(Exception):
    """Raised when attempting to register a batch_code that already exists."""


def register_batch(db: Session, payload: ProduceBatchCreate) -> ProduceBatch:
    """Create a produce batch and record its initial REGISTERED traceability event."""
    existing = db.scalar(
        select(ProduceBatch).where(ProduceBatch.batch_code == payload.batch_code)
    )
    if existing is not None:
        raise DuplicateBatchCodeError(
            f"Batch with code '{payload.batch_code}' is already registered."
        )

    batch = ProduceBatch(
        batch_code=payload.batch_code,
        produce_type=payload.produce_type,
        variety=payload.variety,
        origin_location=payload.origin_location,
        quantity_kg=payload.quantity_kg,
        harvested_at=payload.harvested_at,
        status="REGISTERED",
        notes=payload.notes,
    )
    db.add(batch)
    db.flush()

    initial_event = BatchEvent(
        batch_id=batch.id,
        event_type="REGISTERED",
        location=payload.origin_location,
        actor=payload.actor or "system",
        details={
            "produce_type": payload.produce_type,
            "quantity_kg": payload.quantity_kg,
        },
    )
    db.add(initial_event)

    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise DuplicateBatchCodeError(
            f"Batch with code '{payload.batch_code}' is already registered."
        ) from exc

    db.refresh(batch)
    return batch


def list_batches(
    db: Session,
    *,
    skip: int = 0,
    limit: int = 100,
    produce_type: str | None = None,
    status: str | None = None,
) -> tuple[list[ProduceBatch], int]:
    """Return registered produce batches matching optional filters and the total count."""
    filters = []
    if produce_type:
        filters.append(ProduceBatch.produce_type.ilike(produce_type.strip()))
    if status:
        filters.append(ProduceBatch.status == status.strip().upper())

    count_stmt = select(func.count()).select_from(ProduceBatch).where(*filters)
    total = db.scalar(count_stmt) or 0

    items_stmt = (
        select(ProduceBatch)
        .where(*filters)
        .order_by(ProduceBatch.created_at.desc())
        .offset(skip)
        .limit(limit)
    )
    items = list(db.scalars(items_stmt).all())
    return items, total
