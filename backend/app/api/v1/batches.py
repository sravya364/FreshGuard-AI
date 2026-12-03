"""Endpoints for registering and retrieving produce batches."""

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.schemas.batch import BatchListResponse, ProduceBatchCreate, ProduceBatchResponse
from app.services.batch_service import DuplicateBatchCodeError, list_batches, register_batch

router = APIRouter(prefix="/batches", tags=["batches"])


@router.post(
    "",
    response_model=ProduceBatchResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register a new produce batch",
)
def create_batch(
    payload: ProduceBatchCreate,
    db: Session = Depends(get_db),
) -> ProduceBatchResponse:
    """Register a produce batch and create its initial traceability event."""
    try:
        batch = register_batch(db, payload)
    except DuplicateBatchCodeError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    return ProduceBatchResponse.model_validate(batch)


@router.get(
    "",
    response_model=BatchListResponse,
    summary="Retrieve all registered produce batches",
)
def get_batches(
    skip: int = Query(default=0, ge=0, description="Number of records to skip"),
    limit: int = Query(default=100, ge=1, le=500, description="Maximum records to return"),
    produce_type: str | None = Query(default=None, description="Optional produce type filter"),
    batch_status: str | None = Query(
        default=None,
        alias="status",
        description="Optional batch status filter",
    ),
    db: Session = Depends(get_db),
) -> BatchListResponse:
    """Retrieve registered produce batches ordered from newest to oldest."""
    items, total = list_batches(
        db,
        skip=skip,
        limit=limit,
        produce_type=produce_type,
        status=batch_status,
    )
    return BatchListResponse(
        items=[ProduceBatchResponse.model_validate(item) for item in items],
        total=total,
    )
