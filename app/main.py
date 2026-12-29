"""FastAPI main application entrypoint for VulnBERT Vulnerability Detection Service.

Provides:
- GET  /health      : Runtime status and loaded models
- GET  /models      : Available models catalog
- POST /predict     : Single-model vulnerability prediction
- POST /predict/all : Multi-model comparative prediction
"""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.core.config import settings
from app.routes import health_router, models_router, predict_router, static_scan_router
from app.services.model_loader import model_registry

# Configure logging
logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("vulnbert_api")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan manager to initialize models on startup."""
    logger.info("Initializing VulnBERT Inference Service...")
    model_registry.load_models()
    logger.info("Active models: %s", model_registry.get_loaded_models())
    yield
    logger.info("Shutting down VulnBERT Inference Service...")


app = FastAPI(
    title=settings.SERVICE_NAME,
    version=settings.SERVICE_VERSION,
    description="""
## VulnBERT AI/ML Vulnerability Detection REST API

VulnBERT is an AI-powered static analysis platform designed to detect whether Python source code is **SAFE** or **VULNERABLE**.

### Supported Modeling Backends:
1. **`codebert` (Semantic Transformer)**: 12-layer bidirectional CodeBERT encoder fine-tuned on vulnerability patch datasets. Output: `model_probability` (0.0 to 1.0).
2. **`structural_rf` (Structural Fusion)**: 300-tree Random Forest combining TF-IDF lexical n-grams, AST syntax node frequencies, complexity metrics, and security-relevant API invocations. Output: `model_probability` (0.0 to 1.0).
3. **`tfidf_svm` (Lexical Baseline)**: Word-level TF-IDF (n=1..2) with Linear Support Vector Machine. Output: `decision_margin` (signed distance from hyperplane).

### Critical Security Invariant:
* **Submitted source code is NEVER executed.**
* The API performs pure static analysis, tokenization, and AST inspection. Functions like `eval()`, `exec()`, or shell commands are never invoked on user code.
    """,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)


@app.middleware("http")
async def logging_and_timing_middleware(request: Request, call_next):
    """Structured request logging and performance header middleware."""
    request_id = str(uuid.uuid4())
    start_time = time.perf_counter()

    # Process request
    response = await call_next(request)

    latency_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Response-Time-MS"] = str(latency_ms)

    # Log request metadata (NEVER log submitted code or confidential parameters)
    logger.info(
        "request_id=%s method=%s path=%s status=%d latency_ms=%.2f",
        request_id,
        request.method,
        request.url.path,
        response.status_code,
        latency_ms,
    )
    return response


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Handle Pydantic validation errors with clean, safe messages."""
    errors = []
    for err in exc.errors():
        loc = " -> ".join(str(l) for l in err.get("loc", []))
        msg = err.get("msg", "Validation error")
        errors.append(f"{loc}: {msg}")
    error_summary = "; ".join(errors)
    logger.warning("Request validation failed on %s: %s", request.url.path, error_summary)

    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={"detail": error_summary},
    )


@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception):
    """Fallback handler to prevent internal tracebacks from leaking in production."""
    logger.error("Unhandled server exception on %s: %s", request.url.path, exc, exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "An internal server error occurred during request processing."},
    )


# Register API routers
app.include_router(health_router)
app.include_router(models_router)
app.include_router(predict_router)
app.include_router(static_scan_router)

