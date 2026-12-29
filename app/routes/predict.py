"""Vulnerability prediction routes."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, status

from app.dependencies import get_inference_service
from app.schemas import (
    MultiPredictionRequest,
    MultiPredictionResponse,
    PredictionRequest,
    PredictionResponse,
)
from app.services.inference import InferenceService, ModelUnavailableError

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Prediction"])


@router.post(
    "/predict",
    response_model=PredictionResponse,
    summary="Predict Vulnerability (Single Model)",
    description=(
        "Analyzes submitted Python source code using the chosen model backend (codebert, structural_rf, tfidf_svm). "
        "The code is strictly treated as text data and is NEVER executed. "
        "Returns normalized classification, score, and calibrated risk level."
    ),
    responses={
        200: {"description": "Successful vulnerability prediction."},
        400: {"description": "Invalid input code or model identifier."},
        413: {"description": "Request payload exceeds size limit (64 KB)."},
        503: {"description": "Requested model backend is not loaded or unavailable."},
    },
)
async def predict_single(
    payload: PredictionRequest,
    service: InferenceService = Depends(get_inference_service),
) -> PredictionResponse:
    """Predict vulnerability on Python source code using chosen model."""
    try:
        return service.predict(code=payload.code, model_name=payload.model)
    except ModelUnavailableError as e:
        logger.warning("Requested model unavailable: %s", e)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(e),
        ) from e
    except ValueError as e:
        logger.warning("Invalid prediction request: %s", e)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        ) from e
    except Exception as e:
        logger.error("Unexpected error during inference: %s", e, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal inference failure.",
        ) from e


@router.post(
    "/predict/all",
    response_model=MultiPredictionResponse,
    summary="Predict Vulnerability (All Models Comparative)",
    description=(
        "Executes all available inference backends (CodeBERT, Structural Random Forest, and TF-IDF Linear SVM) "
        "on the submitted Python source code independently. "
        "Allows comparative evaluation across lexical, structural, and semantic paradigms."
    ),
    responses={
        200: {"description": "Successful multi-model predictions."},
        400: {"description": "Invalid input code."},
        413: {"description": "Request payload exceeds size limit (64 KB)."},
        503: {"description": "No model backends are loaded or available."},
    },
)
async def predict_all_models(
    payload: MultiPredictionRequest,
    service: InferenceService = Depends(get_inference_service),
) -> MultiPredictionResponse:
    """Predict vulnerability across all available model backends."""
    try:
        return service.predict_all(code=payload.code)
    except ModelUnavailableError as e:
        logger.warning("Multi-model inference failed due to missing models: %s", e)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(e),
        ) from e
    except ValueError as e:
        logger.warning("Invalid multi-model prediction request: %s", e)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        ) from e
    except Exception as e:
        logger.error("Unexpected error during multi-model inference: %s", e, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal inference failure.",
        ) from e
