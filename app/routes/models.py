"""Models catalog and discovery route."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.dependencies import get_model_registry
from app.schemas import ModelsListResponse
from app.services.model_loader import ModelRegistry

router = APIRouter(tags=["Models"])


@router.get(
    "/models",
    response_model=ModelsListResponse,
    summary="List Available Models",
    description="Returns the list of supported inference models and their current loading status.",
)
async def list_models(
    registry: ModelRegistry = Depends(get_model_registry),
) -> ModelsListResponse:
    """Return available model backends and metadata."""
    info_map = registry.get_model_info_map()
    return ModelsListResponse(
        models=list(info_map.keys()),
        details=info_map,
    )
