"""Pydantic schemas for produce batch registration and retrieval."""

import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ProduceBatchCreate(BaseModel):
    """Payload to register a new produce batch."""

    batch_code: str = Field(..., min_length=2, max_length=64, examples=["FG-2026-0001"])
    produce_type: str = Field(..., min_length=1, max_length=100, examples=["Tomato"])
    variety: str | None = Field(default=None, max_length=100, examples=["Roma"])
    origin_location: str = Field(
        ...,
        min_length=1,
        max_length=255,
        examples=["Salinas Valley Farm #4"],
    )
    quantity_kg: float = Field(..., gt=0, examples=[250.5])
    harvested_at: datetime
    notes: str | None = Field(default=None, max_length=2000)
    actor: str | None = Field(default=None, max_length=120, examples=["intake-operator-01"])

    @field_validator("batch_code", "produce_type", "origin_location")
    @classmethod
    def strip_required_text(cls, value: str) -> str:
        """Trim surrounding whitespace and reject blank strings."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field cannot be blank.")
        return cleaned


class ProduceBatchResponse(BaseModel):
    """Serialized produce batch representation."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    batch_code: str
    produce_type: str
    variety: str | None
    origin_location: str
    quantity_kg: float
    harvested_at: datetime
    status: str
    notes: str | None
    created_at: datetime
    updated_at: datetime


class BatchListResponse(BaseModel):
    """Paginated list of registered produce batches."""

    items: list[ProduceBatchResponse]
    total: int
