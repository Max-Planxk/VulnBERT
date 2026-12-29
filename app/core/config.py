"""Application configuration using Pydantic Settings."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configuration settings for VulnBERT Inference Service."""

    # Service Metadata
    SERVICE_NAME: str = "VulnBERT Vulnerability Detection Service"
    SERVICE_VERSION: str = "0.6.0"
    ENVIRONMENT: str = "production"
    DEBUG: bool = False

    # Server Binding
    HOST: str = "0.0.0.0"
    PORT: int = 8000

    # Security & Input Validation Limits
    MAX_REQUEST_SIZE_BYTES: int = 65536  # 64 KB max code snippet size
    MAX_SEQUENCE_LENGTH: int = 256

    # Model Artifact Paths (Relative to repository root or configurable via env)
    BASE_DIR: Path = Path(__file__).resolve().parent.parent.parent
    CODEBERT_CHECKPOINT: str = "experiments/phase5/models/codebert_seed42_best"
    STRUCTURAL_RF_MODEL: str = "experiments/phase4/models/exp_f_full_fusion_word_random_forest.joblib"
    TFIDF_SVM_MODEL: str = "experiments/phase3/models/word_tfidf_linear_svm.joblib"

    # Execution Device Override ("cuda", "cpu", or None for auto-detection)
    DEVICE: Optional[str] = None

    # Logging
    LOG_LEVEL: str = "INFO"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    def get_absolute_path(self, relative_or_absolute: str) -> Path:
        """Resolve path relative to project BASE_DIR if not already absolute."""
        p = Path(relative_or_absolute)
        if p.is_absolute():
            return p
        return (self.BASE_DIR / p).resolve()


# Global settings instance
settings = Settings()
