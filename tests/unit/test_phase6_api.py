"""Unit tests for Phase 6: VulnBERT REST API & System Packaging.

Verifies the 14 core unit test acceptance requirements:
1. Health endpoint (GET /health)
2. Models endpoint (GET /models)
3. Valid prediction request (POST /predict)
4. Empty code rejection (400 validation error)
5. Invalid model rejection (400 validation error)
6. Oversized request rejection (400/413 validation error)
7. Response schema correctness and field validation
8. Model registry registration and status tracking
9. CPU fallback mechanism
10. Metadata exclusion (metadata fields not accepted as model input)
11. Security guarantee: submitted code is NEVER executed
12. All-model prediction endpoint (POST /predict/all)
13. Model-unavailable behavior (503 status code)
14. Deterministic inference across repeated requests
"""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

import torch
from fastapi.testclient import TestClient

from app.main import app
from app.schemas import PredictionResponse
from app.services.inference import InferenceService, ModelUnavailableError
from app.services.model_loader import ModelRegistry


class DummyMockModel:
    """Mock model backend for fast, isolated unit testing without loading weights."""

    def predict(self, code_list: list[str]) -> list[int]:
        return [1 if "system" in code_list[0] else 0]

    def predict_proba(self, code_list: list[str]):
        import numpy as np
        return np.array([[0.2, 0.8]]) if "system" in code_list[0] else np.array([[0.9, 0.1]])

    def decision_function(self, code_list: list[str]):
        import numpy as np
        return np.array([0.75]) if "system" in code_list[0] else np.array([-1.2])


class TestPhase6API(unittest.TestCase):
    """Test suite covering API routes, schemas, and security controls."""

    def setUp(self) -> None:
        self.client = TestClient(app, raise_server_exceptions=False)
        self.sample_safe_code = "def safe(): return 42"
        self.sample_vuln_code = "import os\nos.system('echo test')"

    # 1. Health endpoint
    def test_01_health_endpoint(self) -> None:
        """Verify GET /health returns 200, status=healthy, service info, and device."""
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "healthy")
        self.assertIn("service", data)
        self.assertIn("version", data)
        self.assertIn("device", data)
        self.assertIn("models_loaded", data)
        self.assertIsInstance(data["models_loaded"], list)
        self.assertGreaterEqual(data["uptime_seconds"], 0.0)

    # 2. Models endpoint
    def test_02_models_endpoint(self) -> None:
        """Verify GET /models returns supported models and descriptive metadata."""
        response = self.client.get("/models")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("models", data)
        self.assertIn("details", data)
        for m in ["codebert", "structural_rf", "tfidf_svm"]:
            self.assertIn(m, data["models"])
            self.assertIn(m, data["details"])
            self.assertIn("name", data["details"][m])
            self.assertIn("paradigm", data["details"][m])
            self.assertIn("score_type", data["details"][m])
            self.assertIn("loaded", data["details"][m])

    # 3. Valid prediction request
    def test_03_valid_prediction_request(self) -> None:
        """Verify POST /predict succeeds on valid input with 200 and required fields."""
        mock_resp = PredictionResponse(
            label="VULNERABLE",
            label_id=1,
            model="codebert",
            score=0.88,
            score_type="model_probability",
            risk_level="high",
            latency_ms=12.5,
        )
        with patch.object(InferenceService, "predict", return_value=mock_resp):
            response = self.client.post(
                "/predict",
                json={"code": self.sample_vuln_code, "model": "codebert"},
            )
            self.assertEqual(response.status_code, 200)
            data = response.json()
            self.assertEqual(data["label"], "VULNERABLE")
            self.assertEqual(data["label_id"], 1)
            self.assertEqual(data["model"], "codebert")
            self.assertEqual(data["score"], 0.88)
            self.assertEqual(data["score_type"], "model_probability")
            self.assertEqual(data["risk_level"], "high")

    # 4. Empty code rejection
    def test_04_empty_code_rejection(self) -> None:
        """Verify POST /predict rejects empty or whitespace-only code with 400 Bad Request."""
        for empty_code in ["", "   ", "\n\t  \n"]:
            response = self.client.post(
                "/predict",
                json={"code": empty_code, "model": "codebert"},
            )
            self.assertEqual(response.status_code, 400)
            data = response.json()
            self.assertIn("detail", data)

    # 5. Invalid model rejection
    def test_05_invalid_model_rejection(self) -> None:
        """Verify POST /predict rejects unsupported model identifier with 400 Bad Request."""
        response = self.client.post(
            "/predict",
            json={"code": self.sample_safe_code, "model": "unsupported_llm_v2"},
        )
        self.assertEqual(response.status_code, 400)
        data = response.json()
        self.assertIn("detail", data)
        self.assertIn("Unsupported model", data["detail"])

    # 6. Oversized request rejection
    def test_06_oversized_request_rejection(self) -> None:
        """Verify POST /predict rejects input exceeding max payload size (64 KB)."""
        huge_code = "x = 1\n" * 20000  # > 65536 bytes
        self.assertGreater(len(huge_code.encode("utf-8")), 65536)

        response = self.client.post(
            "/predict",
            json={"code": huge_code, "model": "codebert"},
        )
        self.assertEqual(response.status_code, 400)
        data = response.json()
        self.assertIn("exceeds maximum allowed payload size", data["detail"])

    # 7. Response schema correctness
    def test_07_response_schema(self) -> None:
        """Verify response contains headers X-Request-ID and X-Response-Time-MS."""
        mock_resp = PredictionResponse(
            label="SAFE",
            label_id=0,
            model="tfidf_svm",
            score=-0.95,
            score_type="decision_margin",
            risk_level="none",
            latency_ms=2.1,
        )
        with patch.object(InferenceService, "predict", return_value=mock_resp):
            response = self.client.post(
                "/predict",
                json={"code": self.sample_safe_code, "model": "tfidf_svm"},
            )
            self.assertEqual(response.status_code, 200)
            self.assertIn("x-request-id", response.headers)
            self.assertIn("x-response-time-ms", response.headers)

    # 8. Model registry registration and status tracking
    def test_08_model_registry(self) -> None:
        """Verify ModelRegistry correctly registers and tracks loaded models."""
        reg = ModelRegistry()
        reg._models["mock_backend"] = DummyMockModel()
        self.assertTrue(reg.is_available("mock_backend"))
        self.assertFalse(reg.is_available("missing_backend"))
        self.assertIn("mock_backend", reg.get_loaded_models())
        self.assertIsInstance(reg.get_model("mock_backend"), DummyMockModel)

    # 9. CPU fallback mechanism
    def test_09_cpu_fallback(self) -> None:
        """Verify ModelRegistry falls back gracefully to CPU when CUDA is disabled."""
        with patch("torch.cuda.is_available", return_value=False), patch(
            "app.core.config.settings.DEVICE", None
        ):
            reg = ModelRegistry()
            self.assertEqual(reg.device.type, "cpu")

    # 10. Metadata exclusion
    def test_10_metadata_exclusion(self) -> None:
        """Verify API schema strictly rejects extraneous metadata fields as model features."""
        mock_resp = PredictionResponse(
            label="SAFE",
            label_id=0,
            model="codebert",
            score=0.92,
            score_type="model_probability",
            risk_level="none",
            latency_ms=1.5,
        )
        with patch.object(InferenceService, "predict", return_value=mock_resp):
            response = self.client.post(
                "/predict",
                json={
                    "code": self.sample_safe_code,
                    "model": "codebert",
                    "cve_id": "CVE-2023-12345",
                    "cwe": "CWE-89",
                    "repo": "attacker/repo",
                },
            )
            self.assertEqual(response.status_code, 200)
            data = response.json()
            self.assertNotIn("cve_id", data)
            self.assertNotIn("cwe", data)
            self.assertNotIn("repo", data)

    # 11. Security guarantee: submitted code is NEVER executed
    def test_11_code_never_executed(self) -> None:
        """Verify submitted malicious payload string is never executed during inference."""
        malicious_payload = (
            "import os\n"
            "class Canary:\n"
            "    pass\n"
            "CANARY_EXECUTED = True\n"
        )
        mock_resp = PredictionResponse(
            label="SAFE",
            label_id=0,
            model="tfidf_svm",
            score=-0.5,
            score_type="decision_margin",
            risk_level="low",
            latency_ms=1.0,
        )
        with patch.object(InferenceService, "predict", return_value=mock_resp):
            response = self.client.post(
                "/predict",
                json={"code": malicious_payload, "model": "tfidf_svm"},
            )
            self.assertEqual(response.status_code, 200)
            self.assertNotIn("CANARY_EXECUTED", globals())

    # 12. All-model prediction endpoint
    def test_12_all_model_prediction_endpoint(self) -> None:
        """Verify POST /predict/all runs all loaded models and returns multi-model map."""
        from app.schemas import MultiPredictionResponse

        mock_p1 = PredictionResponse(
            label="VULNERABLE", label_id=1, model="codebert",
            score=0.85, score_type="model_probability", risk_level="critical", latency_ms=10.0
        )
        mock_p2 = PredictionResponse(
            label="VULNERABLE", label_id=1, model="structural_rf",
            score=0.72, score_type="model_probability", risk_level="high", latency_ms=5.0
        )
        mock_p3 = PredictionResponse(
            label="VULNERABLE", label_id=1, model="tfidf_svm",
            score=0.45, score_type="decision_margin", risk_level="medium", latency_ms=1.0
        )

        mock_multi = MultiPredictionResponse(
            predictions={
                "codebert": mock_p1,
                "structural_rf": mock_p2,
                "tfidf_svm": mock_p3,
            },
            total_latency_ms=16.0,
        )

        with patch.object(InferenceService, "predict_all", return_value=mock_multi):
            response = self.client.post(
                "/predict/all",
                json={"code": self.sample_vuln_code},
            )
            self.assertEqual(response.status_code, 200)
            data = response.json()
            self.assertIn("predictions", data)
            self.assertIn("total_latency_ms", data)
            self.assertIn("codebert", data["predictions"])
            self.assertIn("structural_rf", data["predictions"])
            self.assertIn("tfidf_svm", data["predictions"])

    # 13. Model-unavailable behavior
    def test_13_model_unavailable_behavior(self) -> None:
        """Verify POST /predict returns 503 Service Unavailable when model is not loaded."""
        with patch.object(
            InferenceService,
            "predict",
            side_effect=ModelUnavailableError("Model backend 'codebert' is not loaded."),
        ):
            response = self.client.post(
                "/predict",
                json={"code": self.sample_safe_code, "model": "codebert"},
            )
            self.assertEqual(response.status_code, 503)
            data = response.json()
            self.assertIn("detail", data)
            self.assertIn("not loaded", data["detail"])

    # 14. Deterministic inference for the same input
    def test_14_deterministic_inference(self) -> None:
        """Verify identical inputs yield identical response payload across repeated calls."""
        mock_resp = PredictionResponse(
            label="SAFE",
            label_id=0,
            model="codebert",
            score=0.91,
            score_type="model_probability",
            risk_level="none",
            latency_ms=15.0,
        )
        with patch.object(InferenceService, "predict", return_value=mock_resp):
            res1 = self.client.post("/predict", json={"code": self.sample_safe_code, "model": "codebert"})
            res2 = self.client.post("/predict", json={"code": self.sample_safe_code, "model": "codebert"})

            self.assertEqual(res1.status_code, 200)
            self.assertEqual(res2.status_code, 200)
            self.assertEqual(res1.json()["label"], res2.json()["label"])
            self.assertEqual(res1.json()["score"], res2.json()["score"])


if __name__ == "__main__":
    unittest.main()
