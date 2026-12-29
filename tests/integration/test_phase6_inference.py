"""Integration test for Phase 6: Real model artifact loading and end-to-end API inference.

Tests the full inference stack:
FastAPI TestClient -> Request Validation -> InferenceService -> ModelRegistry -> Real Model Artifacts -> Response.
"""

from __future__ import annotations

import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from app.core.config import settings
from app.main import app
from app.services.model_loader import model_registry


class TestPhase6InferenceIntegration(unittest.TestCase):
    """Integration test suite executing inference against real trained artifacts."""

    @classmethod
    def setUpClass(cls) -> None:
        """Initialize the real model registry with trained Phase 3, 4, and 5 artifacts."""
        model_registry.load_models()
        cls.client = TestClient(app)

    def test_health_with_real_registry(self) -> None:
        """Verify GET /health reports loaded models."""
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "healthy")
        self.assertGreater(len(data["models_loaded"]), 0)

    def test_predict_harmless_function(self) -> None:
        """Verify /predict returns structured prediction on a harmless function."""
        harmless_code = "def hello():\n    return 'hello world'\n"
        # Test against whichever model is loaded (e.g. tfidf_svm or structural_rf or codebert)
        available = model_registry.get_loaded_models()
        self.assertTrue(len(available) > 0, "At least one model artifact must be loaded.")

        target_model = available[0]
        response = self.client.post(
            "/predict",
            json={"code": harmless_code, "model": target_model},
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn(data["label"], ["SAFE", "VULNERABLE"])
        self.assertIn(data["label_id"], [0, 1])
        self.assertEqual(data["model"], target_model)
        self.assertIn("score", data)
        self.assertIn("score_type", data)
        self.assertIn("risk_level", data)
        self.assertGreaterEqual(data["latency_ms"], 0.0)

    def test_predict_command_execution_function(self) -> None:
        """Verify /predict returns structured prediction on command execution snippet."""
        cmd_code = "import os\n\ndef run(user_input):\n    return os.system(user_input)\n"
        for m in model_registry.get_loaded_models():
            response = self.client.post(
                "/predict",
                json={"code": cmd_code, "model": m},
            )
            self.assertEqual(response.status_code, 200)
            data = response.json()
            self.assertIn(data["label"], ["SAFE", "VULNERABLE"])
            self.assertEqual(data["model"], m)

    def test_predict_all_integration(self) -> None:
        """Verify /predict/all runs all loaded models and returns multi-model response."""
        sample_code = "def calculate_total(items):\n    return sum(item.price for item in items)\n"
        response = self.client.post(
            "/predict/all",
            json={"code": sample_code},
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("predictions", data)
        self.assertIn("total_latency_ms", data)
        for m in model_registry.get_loaded_models():
            self.assertIn(m, data["predictions"])
            self.assertIn("label", data["predictions"][m])
            self.assertIn("score", data["predictions"][m])


if __name__ == "__main__":
    unittest.main()
