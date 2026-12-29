"""Inference service executing vulnerability detection across model backends.

Enforces:
1. Pure static code evaluation: Source code is strictly parsed/tokenized as data; never executed.
2. Scientific score honesty: Calibrated probabilities vs raw decision margins.
3. Clean error handling: Model unavailability and inference exceptions.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Literal

import torch

from app.core.config import settings
from app.schemas import MultiPredictionResponse, PredictionResponse
from app.services.model_loader import ModelRegistry, model_registry

logger = logging.getLogger(__name__)


class ModelUnavailableError(Exception):
    """Raised when an inference request targets an unloaded or unavailable model."""


class InferenceService:
    """Orchestrates model inference across CodeBERT, Structural RF, and TF-IDF SVM."""

    def __init__(self, registry: ModelRegistry = model_registry) -> None:
        self.registry = registry

    def _determine_risk_level(
        self,
        label: str,
        score: float,
        score_type: str,
    ) -> Literal["none", "low", "medium", "high", "critical"]:
        """Calibrate risk level based on model score and prediction."""
        if label == "SAFE":
            if score_type == "model_probability":
                return "none" if score >= 0.80 else "low"
            # decision_margin (more negative = more confident safe)
            return "none" if score <= -1.0 else "low"

        # VULNERABLE class risk gradation
        if score_type == "model_probability":
            if score >= 0.85:
                return "critical"
            elif score >= 0.70:
                return "high"
            return "medium"
        else:
            # decision_margin (higher positive = higher confidence)
            if score >= 1.5:
                return "critical"
            elif score >= 0.8:
                return "high"
            return "medium"

    def predict(self, code: str, model_name: str) -> PredictionResponse:
        """Run single-model inference on submitted Python source code.

        The code is analyzed as text/data; it is never executed.
        """
        model_name = model_name.strip().lower()
        if not self.registry.is_available(model_name):
            raise ModelUnavailableError(
                f"Model backend '{model_name}' is not currently loaded or available."
            )

        start_time = time.perf_counter()

        if model_name == "codebert":
            response = self._predict_codebert(code)
        elif model_name == "structural_rf":
            response = self._predict_structural_rf(code)
        elif model_name == "tfidf_svm":
            response = self._predict_tfidf_svm(code)
        else:
            raise ValueError(f"Unknown model identifier: '{model_name}'")

        latency_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
        response.latency_ms = latency_ms

        logger.info(
            "Inference completed: model=%s label=%s score=%.4f (%s) latency_ms=%.2f",
            model_name,
            response.label,
            response.score,
            response.score_type,
            latency_ms,
        )
        return response

    def _predict_codebert(self, code: str) -> PredictionResponse:
        """Execute CodeBERT sequence classification."""
        model = self.registry.get_model("codebert")
        tokenizer = self.registry.get_tokenizer()
        device = self.registry.device

        encoding = tokenizer.tokenize_code(
            code,
            max_length=settings.MAX_SEQUENCE_LENGTH,
            return_tensors="pt",
        )

        input_ids = encoding["input_ids"].to(device)
        attention_mask = encoding["attention_mask"].to(device)

        with torch.no_grad():
            _, logits, probs = model(input_ids, attention_mask)

        # Probabilities: [prob_safe, prob_vuln]
        probs_np = probs.cpu().numpy()[0]
        prob_vuln = float(probs_np[1])

        label_str: Literal["SAFE", "VULNERABLE"] = "VULNERABLE" if prob_vuln >= 0.5 else "SAFE"
        label_id = 1 if label_str == "VULNERABLE" else 0
        score = round(prob_vuln if label_str == "VULNERABLE" else float(probs_np[0]), 4)
        risk = self._determine_risk_level(label_str, score, "model_probability")

        return PredictionResponse(
            label=label_str,
            label_id=label_id,
            model="codebert",
            score=score,
            score_type="model_probability",
            risk_level=risk,
            latency_ms=0.0,
        )

    def _predict_structural_rf(self, code: str) -> PredictionResponse:
        """Execute Phase 4 Full Fusion Random Forest pipeline."""
        pipeline = self.registry.get_model("structural_rf")

        pred_id = int(pipeline.predict([code])[0])
        probs = pipeline.predict_proba([code])[0]
        prob_vuln = float(probs[1])

        label_str: Literal["SAFE", "VULNERABLE"] = "VULNERABLE" if pred_id == 1 else "SAFE"
        score = round(prob_vuln if label_str == "VULNERABLE" else float(probs[0]), 4)
        risk = self._determine_risk_level(label_str, score, "model_probability")

        return PredictionResponse(
            label=label_str,
            label_id=pred_id,
            model="structural_rf",
            score=score,
            score_type="model_probability",
            risk_level=risk,
            latency_ms=0.0,
        )

    def _predict_tfidf_svm(self, code: str) -> PredictionResponse:
        """Execute Phase 3 Word TF-IDF + Linear SVM pipeline."""
        pipeline = self.registry.get_model("tfidf_svm")

        pred_id = int(pipeline.predict([code])[0])
        decision_margin = float(pipeline.decision_function([code])[0])

        label_str: Literal["SAFE", "VULNERABLE"] = "VULNERABLE" if pred_id == 1 else "SAFE"
        score = round(decision_margin, 4)
        risk = self._determine_risk_level(label_str, score, "decision_margin")

        return PredictionResponse(
            label=label_str,
            label_id=pred_id,
            model="tfidf_svm",
            score=score,
            score_type="decision_margin",
            risk_level=risk,
            latency_ms=0.0,
        )

    def predict_all(self, code: str) -> MultiPredictionResponse:
        """Execute all available models independently on the same code."""
        start_time = time.perf_counter()
        predictions: Dict[str, PredictionResponse] = {}

        loaded_models = self.registry.get_loaded_models()
        if not loaded_models:
            raise ModelUnavailableError("No model backends are currently loaded.")

        for m_name in loaded_models:
            predictions[m_name] = self.predict(code, m_name)

        total_latency = round((time.perf_counter() - start_time) * 1000.0, 2)
        return MultiPredictionResponse(
            predictions=predictions,
            total_latency_ms=total_latency,
        )


# Global service instance
inference_service = InferenceService()
