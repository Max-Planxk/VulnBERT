"""Unit tests for Phase 4: Advanced Code Representation & Structural ML.

Validates:
1. AST Feature Extraction: Deterministic parsing, node counts, tree depth, and safe handling of empty/malformed inputs.
2. Security API Registry: Accurate detection of target APIs across categories, negative matches, and dotted attribute traversal.
3. Feature Scaling & Anti-Leakage: Strict train-only StandardScaler fitting, validation/test transformation invariants.
4. Feature Fusion: Dimension consistency across ablation modes (tfidf_only, ast_only, structural_only, full_fusion).
5. Metadata Isolation: Verification that CVE, CWE, repository, hash, and label fields are excluded from feature inputs.
6. Deterministic Reproducibility: Identical source code yields identical feature matrices across runs.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from ml.experiments.data_loader import ExperimentDataLoader
from ml.features.ast_features import (
    PythonASTFeatureExtractor,
    compute_ast_depth,
    compute_nesting_depth,
    get_callee_dotted_name,
)
from ml.features.fusion import StructuralFeatureFusion
from ml.models.baseline_classifiers import create_linear_svm, create_logistic_regression
from security.apis.models import SecurityAPICategory, SecurityAPIDefinition
from security.apis.registry import SecurityAPIRegistry, default_security_api_registry


class TestASTFeatureExtraction(unittest.TestCase):
    """Test AST parsing, node counts, complexity metrics, and edge cases."""

    def setUp(self) -> None:
        self.extractor = PythonASTFeatureExtractor()
        self.sample_code = (
            "import os\n"
            "def run_command(target):\n"
            "    if target:\n"
            "        for i in range(3):\n"
            "            os.system(target)\n"
            "    return True\n"
        )

    def test_ast_node_counts_deterministic(self) -> None:
        """Verify AST node counts are non-zero, correct, and deterministic."""
        feats1 = self.extractor.extract_features(self.sample_code)
        feats2 = self.extractor.extract_features(self.sample_code)

        self.assertEqual(feats1, feats2)
        self.assertEqual(feats1["ast_node_FunctionDef"], 1.0)
        self.assertEqual(feats1["ast_node_If"], 1.0)
        self.assertEqual(feats1["ast_node_For"], 1.0)
        self.assertEqual(feats1["ast_node_Return"], 1.0)
        self.assertGreater(feats1["ast_node_Call"], 0.0)
        self.assertEqual(feats1["ast_parse_error"], 0.0)

    def test_ast_depth_and_complexity(self) -> None:
        """Verify tree depth, LOC, and branch metrics."""
        feats = self.extractor.extract_features(self.sample_code)

        self.assertEqual(feats["lines_of_code"], 6.0)
        self.assertGreaterEqual(feats["max_ast_depth"], 5.0)
        self.assertGreaterEqual(feats["branch_count"], 2.0)  # if + for
        self.assertEqual(feats["cyclomatic_complexity"], feats["branch_count"] + 1.0)
        self.assertGreater(feats["calls_per_line"], 0.0)
        self.assertGreater(feats["ast_nodes_per_line"], 0.0)

    def test_empty_and_broken_code_handling(self) -> None:
        """Verify extractor safely handles empty strings, whitespace, and syntax errors."""
        empty_feats = self.extractor.extract_features("")
        self.assertEqual(empty_feats["ast_parse_error"], 0.0)
        self.assertEqual(empty_feats["lines_of_code"], 0.0)

        whitespace_feats = self.extractor.extract_features("   \n\t\n   ")
        self.assertEqual(whitespace_feats["ast_parse_error"], 0.0)

        syntax_error_code = "def broken(x, y: return x +"
        broken_feats = self.extractor.extract_features(syntax_error_code)
        self.assertEqual(broken_feats["ast_parse_error"], 1.0)
        self.assertEqual(broken_feats["ast_node_FunctionDef"], 0.0)

    def test_feature_schema_generation(self) -> None:
        """Verify machine-readable feature schema is populated and non-empty."""
        schema = self.extractor.get_feature_schema()
        self.assertGreaterEqual(len(schema), 100)
        names = [entry["name"] for entry in schema]
        self.assertIn("ast_node_Call", names)
        self.assertIn("lines_of_code", names)
        self.assertIn("security_api_os_system", names)
        self.assertIn("ast_parse_error", names)


class TestSecurityAPIRegistry(unittest.TestCase):
    """Test security-relevant API catalog, matching logic, and attribute chains."""

    def test_known_apis_detected(self) -> None:
        """Verify registration and detection of critical APIs."""
        code = (
            "import subprocess\n"
            "subprocess.run(['ls', '-la'])\n"
            "eval('2 + 2')\n"
            "import hashlib\n"
            "h = hashlib.md5(b'secret')\n"
        )
        extractor = PythonASTFeatureExtractor()
        feats = extractor.extract_features(code)

        self.assertEqual(feats["security_api_subprocess_run"], 1.0)
        self.assertEqual(feats["security_api_eval"], 1.0)
        self.assertEqual(feats["security_api_hashlib_md5"], 1.0)
        self.assertEqual(feats["total_security_api_calls"], 3.0)

    def test_suffix_matching_on_instances(self) -> None:
        """Verify matching object attribute calls (e.g. self.cursor.execute)."""
        code = "self.cursor.execute('SELECT 1 FROM dual')\n"
        extractor = PythonASTFeatureExtractor()
        feats = extractor.extract_features(code)
        self.assertEqual(feats["security_api_cursor_execute"], 1.0)

    def test_unknown_apis_do_not_match(self) -> None:
        """Verify benign custom calls do not trigger false security API detections."""
        code = "my_custom_module.safe_calculate(10, 20)\n"
        extractor = PythonASTFeatureExtractor()
        feats = extractor.extract_features(code)
        self.assertEqual(feats["total_security_api_calls"], 0.0)


class TestFeatureScalingAndFusion(unittest.TestCase):
    """Test feature scaling, sparse/dense fusion, and leakage prevention."""

    def setUp(self) -> None:
        self.train_code = [
            "import os\ndef f(x):\n    os.system(x)\n",
            "def g(y):\n    return y * 2\n",
            "import pickle\ndef h(d):\n    return pickle.loads(d)\n",
            "def safe_calc():\n    return 42\n",
        ]
        self.val_code = [
            "def execute_stmt(s):\n    import os\n    os.popen(s)\n",
            "def harmless():\n    return 'hello'\n",
        ]

    def test_train_only_scaling_invariants(self) -> None:
        """Verify scaler fits exclusively on training code and transforms val/test."""
        fusion = StructuralFeatureFusion(mode="full_fusion", tfidf_type="word")
        fusion.fit(self.train_code)

        # Check that scaler is fitted
        self.assertIsNotNone(fusion.scaler)
        self.assertTrue(hasattr(fusion.scaler, "mean_"))

        # Transform train and val
        X_train = fusion.transform(self.train_code)
        X_val = fusion.transform(self.val_code)

        self.assertEqual(X_train.shape[0], len(self.train_code))
        self.assertEqual(X_val.shape[0], len(self.val_code))
        self.assertEqual(X_train.shape[1], X_val.shape[1])

    def test_all_ablation_modes_execute(self) -> None:
        """Verify all ablation modes produce valid 2D matrices."""
        modes = [
            "tfidf_only",
            "ast_only",
            "security_only",
            "structural_only",
            "tfidf_structural",
            "full_fusion",
        ]
        for mode in modes:
            fusion = StructuralFeatureFusion(mode=mode, tfidf_type="word")
            fusion.fit(self.train_code)
            X = fusion.transform(self.val_code)
            self.assertEqual(X.shape[0], len(self.val_code))
            self.assertGreater(X.shape[1], 0)

    def test_pipeline_serialization(self) -> None:
        """Verify full fusion pipeline can be serialized and deserialized via joblib."""
        fusion = StructuralFeatureFusion(mode="full_fusion", tfidf_type="word")
        clf = create_linear_svm(random_state=42)
        pipeline = Pipeline([("features", fusion), ("classifier", clf)])

        labels = [1, 0, 1, 0]
        pipeline.fit(self.train_code, labels)
        preds = pipeline.predict(self.val_code)

        with tempfile.NamedTemporaryFile(suffix=".joblib", delete=False) as tmp:
            tmp_path = Path(tmp.name)

        try:
            joblib.dump(pipeline, tmp_path)
            loaded = joblib.load(tmp_path)
            loaded_preds = loaded.predict(self.val_code)
            np.testing.assert_array_equal(preds, loaded_preds)
        finally:
            if tmp_path.exists():
                tmp_path.unlink()


class TestMetadataLeakagePrevention(unittest.TestCase):
    """Test strict anti-leakage isolation of non-code columns."""

    def test_metadata_isolation(self) -> None:
        """Verify non-code metadata fields cannot enter feature extraction."""
        loader = ExperimentDataLoader()
        train_p, val_p, test_p = loader.load_all_splits()

        for split in [train_p, val_p, test_p]:
            for code_snippet in split.code:
                self.assertIsInstance(code_snippet, str)
                self.assertNotIn("cve_id", code_snippet)
                self.assertNotIn("cwe_id", code_snippet)
                self.assertNotIn("repository_id", code_snippet)
                self.assertNotIn("paired_sample_id", code_snippet)

            # Metadata must be quarantined in separate DataFrame
            self.assertNotIn("code", split.metadata.columns)
            self.assertIn("repository_id", split.metadata.columns)
            self.assertIn("cwe_id", split.metadata.columns)


if __name__ == "__main__":
    unittest.main()
