"""FastAPI application entrypoint for FreshGuard AI."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.router import api_router, health_router
from app.core.config import get_settings
from app.services.inspection_service import load_vision_model_safe


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Load the CV model once on application startup and release references on shutdown."""
    settings = get_settings()
    bundle, load_error = load_vision_model_safe(settings.resolved_cv_model_dir)
    application.state.vision_bundle = bundle
    application.state.vision_load_error = load_error
    try:
        yield
    finally:
        application.state.vision_bundle = None
        application.state.vision_load_error = None


def create_application() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    settings = get_settings()

    application = FastAPI(
        title=settings.app_name,
        description="AI-powered fruit and vegetable quality monitoring and food-waste prevention platform.",
        version="0.3.0",
        debug=settings.debug,
        lifespan=lifespan,
    )

    if settings.cors_origins_list:
        application.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins_list,
            allow_credentials=False,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["Content-Type", "Accept"],
        )

    application.include_router(health_router)
    application.include_router(api_router, prefix=settings.api_v1_prefix)

    @application.get("/", include_in_schema=False)
    def root() -> dict[str, str]:
        return {
            "service": settings.app_name,
            "docs": "/docs",
            "health": "/health",
        }

    return application


app = create_application()
