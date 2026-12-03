"""Health-check endpoint verifying application, database, and CV model readiness."""

from fastapi import APIRouter, Depends, Request, Response, status
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.session import check_database_connection, get_db
from app.schemas.health import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse, summary="Service and database health check")
def health_check(
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
) -> HealthResponse:
    """Return service status, live PostgreSQL connectivity, and loaded CV model status."""
    settings = get_settings()
    is_db_up = check_database_connection(db)
    vision_bundle = getattr(request.app.state, "vision_bundle", None)
    vision_status = "loaded" if vision_bundle is not None else "unavailable"
    vision_version = getattr(vision_bundle, "model_version", None)

    if not is_db_up:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return HealthResponse(
            status="degraded",
            service=settings.app_name,
            environment=settings.app_env,
            database="disconnected",
            vision_model=vision_status,
            vision_model_version=vision_version,
        )

    service_status = "ok" if vision_bundle is not None else "degraded"
    return HealthResponse(
        status=service_status,
        service=settings.app_name,
        environment=settings.app_env,
        database="connected",
        vision_model=vision_status,
        vision_model_version=vision_version,
    )
