"""Static analysis scan routes for VulnBERT."""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, status

from app.schemas import StaticScanRequest, StaticScanResponse
from security.static_analysis.engine import default_static_engine

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Static Analysis"])


@router.post(
    "/scan/static",
    response_model=StaticScanResponse,
    summary="Static Analysis Security Scan",
    description=(
        "Analyzes Python source code using deterministic heuristic rules, "
        "Shannon entropy secret scanning, and intra-procedural AST taint tracking. "
        "The code is strictly analyzed as text data and is NEVER executed. "
        "Returns concrete line-level findings, CWE mappings, confidence scores, and remediation advice."
    ),
    responses={
        200: {"description": "Successful static analysis scan."},
        400: {"description": "Invalid source code input."},
        413: {"description": "Request payload exceeds size limit (64 KB)."},
    },
)
async def scan_static_code(payload: StaticScanRequest) -> StaticScanResponse:
    """Execute static analysis scan on submitted Python source code."""
    try:
        return default_static_engine.scan(code=payload.code)
    except ValueError as e:
        logger.warning("Invalid static scan request: %s", e)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        ) from e
    except Exception as e:
        logger.error("Unexpected error during static analysis: %s", e, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal static analysis failure.",
        ) from e
