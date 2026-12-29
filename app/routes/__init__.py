"""API route modules."""

from app.routes.health import router as health_router
from app.routes.models import router as models_router
from app.routes.predict import router as predict_router
from app.routes.static_scan import router as static_scan_router

__all__ = ["health_router", "models_router", "predict_router", "static_scan_router"]
