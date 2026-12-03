"""Health-check response schema."""

from typing import Literal

from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Represents service, database, and CV model readiness status."""

    status: Literal["ok", "degraded"]
    service: str
    environment: str
    database: Literal["connected", "disconnected"]
    vision_model: Literal["loaded", "unavailable"]
    vision_model_version: str | None = None
