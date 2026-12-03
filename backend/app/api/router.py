"""Central API router registration."""

from fastapi import APIRouter

from app.api.v1 import batches, health, inspections

api_router = APIRouter()
api_router.include_router(batches.router)
api_router.include_router(inspections.router)

health_router = APIRouter()
health_router.include_router(health.router)
