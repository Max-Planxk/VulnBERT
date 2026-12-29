"""Model loader and registry for VulnBERT inference backends.

Manages startup loading, device placement, and in-memory caching of:
1. CodeBERT Sequence Classifier (Phase 5)
2. Structural Full Fusion Random Forest (Phase 4)
3. Lexical TF-IDF Linear SVM (Phase 3)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import torch

from app.core.config import settings
from app.schemas import ModelInfo
from ml.models.transformer_classifier import CodeTransformerClassifier
from ml.transformers.tokenizer import CodeTokenizer

logger = logging.getLogger(__name__)


class ModelRegistry:
    """Singleton registry holding loaded model pipelines and devices."""

    def __init__(self) -> None:
        self.device: torch.device = self._determine_device()
        self._models: Dict[str, Any] = {}
        self._tokenizer: Optional[CodeTokenizer] = None
        self._loading_errors: Dict[str, str] = {}
        self._is_initialized: bool = False

    def _determine_device(self) -> torch.device:
        """Determine PyTorch compute device."""
        if settings.DEVICE:
            dev = torch.device(settings.DEVICE)
            logger.info("Using configured device override: %s", dev)
            return dev
        if torch.cuda.is_available():
            dev = torch.device("cuda")
            logger.info("CUDA GPU detected: %s", torch.cuda.get_device_name(0))
            return dev
        dev = torch.device("cpu")
        logger.info("CUDA not available. Using CPU execution.")
        return dev

    def load_models(self, force_reload: bool = False) -> None:
        """Load all inference model artifacts into memory."""
        if self._is_initialized and not force_reload:
            return

        logger.info("Initializing ModelRegistry on device: %s", self.device)

        # 1. CodeBERT Semantic Transformer
        codebert_path = settings.get_absolute_path(settings.CODEBERT_CHECKPOINT)
        if codebert_path.exists():
            try:
                logger.info("Loading CodeBERT checkpoint from %s...", codebert_path)
                model = CodeTransformerClassifier.load_checkpoint(codebert_path, device=self.device)
                model.eval()
                tokenizer = CodeTokenizer.from_pretrained(
                    str(codebert_path),
                    max_length=settings.MAX_SEQUENCE_LENGTH,
                )
                self._models["codebert"] = model
                self._tokenizer = tokenizer
                logger.info("CodeBERT loaded successfully.")
            except Exception as e:
                logger.error("Failed to load CodeBERT checkpoint: %s", e, exc_info=True)
                self._loading_errors["codebert"] = str(e)
        else:
            logger.warning("CodeBERT checkpoint not found at %s", codebert_path)
            self._loading_errors["codebert"] = f"Artifact not found at {codebert_path}"

        # 2. Phase 4 Structural Random Forest
        rf_path = settings.get_absolute_path(settings.STRUCTURAL_RF_MODEL)
        if rf_path.exists():
            try:
                logger.info("Loading Structural Random Forest pipeline from %s...", rf_path)
                rf_pipeline = joblib.load(rf_path)
                self._models["structural_rf"] = rf_pipeline
                logger.info("Structural Random Forest pipeline loaded successfully.")
            except Exception as e:
                logger.error("Failed to load Structural RF pipeline: %s", e, exc_info=True)
                self._loading_errors["structural_rf"] = str(e)
        else:
            logger.warning("Structural RF model artifact not found at %s", rf_path)
            self._loading_errors["structural_rf"] = f"Artifact not found at {rf_path}"

        # 3. Phase 3 TF-IDF Linear SVM
        svm_path = settings.get_absolute_path(settings.TFIDF_SVM_MODEL)
        if svm_path.exists():
            try:
                logger.info("Loading TF-IDF Linear SVM pipeline from %s...", svm_path)
                svm_pipeline = joblib.load(svm_path)
                self._models["tfidf_svm"] = svm_pipeline
                logger.info("TF-IDF Linear SVM pipeline loaded successfully.")
            except Exception as e:
                logger.error("Failed to load TF-IDF Linear SVM pipeline: %s", e, exc_info=True)
                self._loading_errors["tfidf_svm"] = str(e)
        else:
            logger.warning("TF-IDF SVM model artifact not found at %s", svm_path)
            self._loading_errors["tfidf_svm"] = f"Artifact not found at {svm_path}"

        self._is_initialized = True

    def is_available(self, model_identifier: str) -> bool:
        """Check if a specific model backend is loaded."""
        return model_identifier in self._models

    def get_model(self, model_identifier: str) -> Any:
        """Retrieve model object."""
        if model_identifier not in self._models:
            raise KeyError(
                f"Model '{model_identifier}' is not loaded. Error: {self._loading_errors.get(model_identifier, 'Unloaded')}"
            )
        return self._models[model_identifier]

    def get_tokenizer(self) -> CodeTokenizer:
        """Retrieve CodeBERT tokenizer."""
        if self._tokenizer is None:
            raise RuntimeError("CodeBERT tokenizer is not loaded.")
        return self._tokenizer

    def get_loaded_models(self) -> List[str]:
        """Return list of identifiers for currently loaded models."""
        return list(self._models.keys())

    def get_model_info_map(self) -> Dict[str, ModelInfo]:
        """Construct detailed metadata for all supported models."""
        definitions = {
            "codebert": ModelInfo(
                identifier="codebert",
                name="CodeBERT Bidirectional Transformer",
                paradigm="semantic_transformer",
                score_type="model_probability",
                loaded="codebert" in self._models,
                description="12-layer pretrained CodeBERT encoder fine-tuned for semantic vulnerability detection.",
            ),
            "structural_rf": ModelInfo(
                identifier="structural_rf",
                name="Structural Full Fusion Random Forest",
                paradigm="structural_fusion",
                score_type="model_probability",
                loaded="structural_rf" in self._models,
                description="300-tree Random Forest fitted on TF-IDF + AST syntax nodes + complexity + security API features.",
            ),
            "tfidf_svm": ModelInfo(
                identifier="tfidf_svm",
                name="TF-IDF Word Linear SVM",
                paradigm="lexical_tfidf",
                score_type="decision_margin",
                loaded="tfidf_svm" in self._models,
                description="Linear Support Vector Machine fitted on word-level TF-IDF n-grams (n=1..2).",
            ),
        }
        return definitions


# Global registry singleton
model_registry = ModelRegistry()
