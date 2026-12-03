"""Pydantic schemas for CV fruit quality inspection endpoints."""

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict


class InspectionPredictionResponse(BaseModel):
    """Structured trust-aware prediction output from POST /api/v1/inspections."""

    inspection_id: uuid.UUID | None = None
    batch_id: uuid.UUID | None = None
    saved_to_batch: bool
    model_version: str
    predicted_fruit: str
    predicted_quality_class: str
    predicted_class: str
    confidence: float
    fruit_confidence: float
    confidence_threshold: float
    needs_human_review: bool
    human_review_status: Literal["APPROVED_AUTO", "NEEDS_HUMAN_REVIEW"]
    review_reasons: list[str]
    image_quality_warnings: list[str]
    image_metadata: dict[str, Any]
    class_probabilities: dict[str, float]
    scope_limitation: str


class InspectionRecordResponse(BaseModel):
    """Serialized inspection record retrieved from the database."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    batch_id: uuid.UUID
    inspector_type: str
    inspector_id: str | None
    quality_grade: str | None
    freshness_score: float | None
    defect_notes: str | None
    image_uri: str | None
    extra_metadata: dict[str, Any] | None
    inspected_at: datetime
    created_at: datetime


class InspectionListResponse(BaseModel):
    """Paginated list of saved inspections."""

    items: list[InspectionRecordResponse]
    total: int
