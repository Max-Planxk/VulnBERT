"""FastAPI dependency injection providers."""

from __future__ import annotations

from app.core.config import Settings, settings
from app.services.inference import InferenceService, inference_service
from app.services.model_loader import ModelRegistry, model_registry


def get_settings() -> Settings:
    """Provide application configuration settings."""
    return settings


def get_model_registry() -> ModelRegistry:
    """Provide loaded model registry singleton."""
    return model_registry


def get_inference_service() -> InferenceService:
    """Provide inference service singleton."""
    return inference_service
