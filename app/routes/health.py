"""Health check route."""

from __future__ import annotations

import time

from fastapi import APIRouter, Depends

from app.core.config import Settings
from app.dependencies import get_model_registry, get_settings
from app.schemas import HealthResponse
from app.services.model_loader import ModelRegistry

router = APIRouter(tags=["Health"])
_START_TIME = time.time()


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Service Health Check",
    description="Returns service availability, host execution device, and active loaded models.",
)
async def check_health(
    settings: Settings = Depends(get_settings),
    registry: ModelRegistry = Depends(get_model_registry),
) -> HealthResponse:
    """Return runtime health status and active models."""
    uptime = round(time.time() - _START_TIME, 2)
    device_str = str(registry.device)

    return HealthResponse(
        status="healthy",
        service=settings.SERVICE_NAME,
        version=settings.SERVICE_VERSION,
        device=device_str,
        models_loaded=registry.get_loaded_models(),
        uptime_seconds=uptime,
    )
