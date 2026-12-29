"""Pydantic schemas for VulnBERT REST API request validation and response normalization."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator

SUPPORTED_MODELS = ("codebert", "structural_rf", "tfidf_svm")


class PredictionRequest(BaseModel):
    """Request payload for single-model vulnerability prediction."""

    code: str = Field(
        ...,
        description="Python source code to inspect for security vulnerabilities.",
        examples=["import os\nos.system(user_input)"],
    )
    model: str = Field(
        default="codebert",
        description="Model identifier: 'codebert', 'structural_rf', or 'tfidf_svm'.",
        examples=["codebert"],
    )

    @field_validator("code")
    @classmethod
    def validate_code(cls, v: str) -> str:
        if not isinstance(v, str):
            raise ValueError("Code input must be a string.")
        stripped = v.strip()
        if not stripped:
            raise ValueError("Code input cannot be empty.")
        if len(v.encode("utf-8")) > 65536:
            raise ValueError("Code input exceeds maximum allowed payload size (64 KB).")
        return v

    @field_validator("model")
    @classmethod
    def validate_model(cls, v: str) -> str:
        if not isinstance(v, str):
            raise ValueError("Model identifier must be a string.")
        cleaned = v.strip().lower()
        if cleaned not in SUPPORTED_MODELS:
            raise ValueError(
                f"Unsupported model '{v}'. Supported models are: {list(SUPPORTED_MODELS)}"
            )
        return cleaned


class MultiPredictionRequest(BaseModel):
    """Request payload for multi-model comparative vulnerability prediction."""

    code: str = Field(
        ...,
        description="Python source code to inspect across all available models.",
        examples=["import os\nos.system(user_input)"],
    )

    @field_validator("code")
    @classmethod
    def validate_code(cls, v: str) -> str:
        if not isinstance(v, str):
            raise ValueError("Code input must be a string.")
        stripped = v.strip()
        if not stripped:
            raise ValueError("Code input cannot be empty.")
        if len(v.encode("utf-8")) > 65536:
            raise ValueError("Code input exceeds maximum allowed payload size (64 KB).")
        return v


class PredictionResponse(BaseModel):
    """Normalized prediction response."""

    label: Literal["SAFE", "VULNERABLE"] = Field(
        ...,
        description="Predicted vulnerability classification.",
    )
    label_id: int = Field(
        ...,
        description="Binary label integer: 0 for SAFE, 1 for VULNERABLE.",
    )
    model: str = Field(
        ...,
        description="Identifier of the model used for inference.",
    )
    score: float = Field(
        ...,
        description="Confidence metric (calibrated probability or raw decision margin).",
    )
    score_type: Literal["model_probability", "decision_margin"] = Field(
        ...,
        description="Semantics of score: 'model_probability' (0.0 to 1.0) or 'decision_margin' (signed float).",
    )
    risk_level: Literal["none", "low", "medium", "high", "critical"] = Field(
        ...,
        description="Categorical risk rating based on score and label.",
    )
    latency_ms: float = Field(
        ...,
        description="Inference execution latency in milliseconds.",
    )


class MultiPredictionResponse(BaseModel):
    """Comparative response aggregating individual predictions across all backends."""

    predictions: Dict[str, PredictionResponse] = Field(
        ...,
        description="Mapping of model identifier to individual prediction response.",
    )
    total_latency_ms: float = Field(
        ...,
        description="Cumulative inference duration in milliseconds across all backends.",
    )


class ModelInfo(BaseModel):
    """Metadata describing an inference model backend."""

    identifier: str = Field(..., description="Unique model identifier used in API requests.")
    name: str = Field(..., description="Human-readable model name.")
    paradigm: str = Field(..., description="Modeling paradigm (semantic_transformer, structural_fusion, lexical_tfidf).")
    score_type: Literal["model_probability", "decision_margin"] = Field(
        ...,
        description="Score type output by this model.",
    )
    loaded: bool = Field(..., description="Whether the model artifact is loaded and ready for inference.")
    description: str = Field(..., description="Brief technical description.")


class ModelsListResponse(BaseModel):
    """Response payload listing available models and their loading status."""

    models: List[str] = Field(..., description="List of supported model identifiers.")
    details: Dict[str, ModelInfo] = Field(
        ...,
        description="Dictionary providing detailed metadata for each model.",
    )


class HealthResponse(BaseModel):
    """Service health and runtime status."""

    status: str = Field(default="healthy", description="Operational health status.")
    service: str = Field(..., description="Service name.")
    version: str = Field(..., description="Service version.")
    device: str = Field(..., description="Inference execution device ('cuda' or 'cpu').")
    models_loaded: List[str] = Field(..., description="List of model backends currently loaded in memory.")
    uptime_seconds: float = Field(..., description="Service uptime in seconds.")


class StaticScanRequest(BaseModel):
    """Request payload for deterministic static analysis and heuristic scanning."""

    code: str = Field(
        ...,
        description="Python source code to inspect for security vulnerabilities using static analysis.",
        examples=["import os\nos.system(user_input)"],
    )

    @field_validator("code")
    @classmethod
    def validate_code(cls, v: str) -> str:
        if not isinstance(v, str):
            raise ValueError("Code input must be a string.")
        stripped = v.strip()
        if not stripped:
            raise ValueError("Code input cannot be empty.")
        if len(v.encode("utf-8")) > 65536:
            raise ValueError("Code input exceeds maximum allowed payload size (64 KB).")
        return v


# Re-export StaticScanResult as StaticScanResponse for API clarity
from security.static_analysis.models import StaticFinding, StaticScanResult as StaticScanResponse

