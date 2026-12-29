"""Unit tests for Phase 3: Classical Machine Learning Baselines.

Validates:
1. TF-IDF vectorization: strict train-only fitting, transformed validation/test shapes,
   and determinism.
2. Label integrity: SAFE=0, VULNERABLE=1 mapping and error handling on invalid labels.
3. Model training and serialization: Logistic Regression, Linear SVM, and Random Forest
   pipeline execution, prediction shapes, and joblib round-trip reproducibility.
4. Metric calculations: Accuracy, Precision, Recall, F1, FNR, FPR, and 2x2 confusion matrix integrity.
5. Anti-leakage verification: programmatic proof that metadata (repo, CVE, CWE, hash, pairs)
   is strictly excluded from feature extraction and model inputs.
6. Edge case robustness: handling of empty/whitespace strings, unseen tokens, and single-line functions.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from ml.evaluation.metrics import calculate_metrics
from ml.experiments.data_loader import INT_TO_LABEL, LABEL_TO_INT, ExperimentDataLoader
from ml.features.tfidf import build_char_tfidf, build_word_tfidf, get_vectorizer
from ml.models.baseline_classifiers import (
    create_linear_svm,
    create_logistic_regression,
    create_majority_baseline,
    create_random_forest,
    get_model,
)


class TestTFIDFVectorization(unittest.TestCase):
    """Test TF-IDF feature extraction and leakage prevention."""

    def setUp(self) -> None:
        self.train_corpus = [
            "def authenticate(user, password):\n    query = f'SELECT * FROM users WHERE name={user}'\n    db.execute(query)",
            "def sanitize_input(val):\n    return html.escape(val)",
            "def run_command(cmd):\n    import subprocess\n    subprocess.call(cmd, shell=True)",
            "def get_user_profile(user_id):\n    return db.query(User).filter_by(id=user_id).first()",
        ]
        self.val_corpus = [
            "def execute_sql(stmt):\n    cursor.execute(stmt)",  # contains seen and unseen tokens
            "def harmless_fn():\n    return 42",
        ]

    def test_train_only_fit_and_fixed_vocabulary(self) -> None:
        """Verify vectorizer fits only on training corpus and does not adapt on val transform."""
        vec = build_word_tfidf(ngram_range=(1, 2), min_df=1)
        X_train = vec.fit_transform(self.train_corpus)
        train_vocab = dict(vec.vocabulary_)
        train_vocab_size = len(train_vocab)

        self.assertEqual(X_train.shape[0], len(self.train_corpus))
        self.assertEqual(X_train.shape[1], train_vocab_size)

        # Transform validation set without fitting
        X_val = vec.transform(self.val_corpus)
        self.assertEqual(X_val.shape[0], len(self.val_corpus))
        self.assertEqual(X_val.shape[1], train_vocab_size)

        # Vocabulary must be unchanged
        self.assertEqual(vec.vocabulary_, train_vocab)

    def test_char_tfidf_subword_extraction(self) -> None:
        """Verify character n-grams capture syntax fragments."""
        char_vec = build_char_tfidf(ngram_range=(3, 5), min_df=1)
        X_char = char_vec.fit_transform(self.train_corpus)
        self.assertGreater(X_char.shape[1], 50)
        # Verify sublinear TF scales values properly (all non-negative, <= 1.0)
        self.assertTrue((X_char.data >= 0).all())
        self.assertTrue((X_char.data <= 1.0).all())

    def test_reproducibility(self) -> None:
        """Verify deterministic feature matrix generation across runs."""
        vec1 = build_word_tfidf(ngram_range=(1, 2), min_df=1)
        X1 = vec1.fit_transform(self.train_corpus).toarray()

        vec2 = build_word_tfidf(ngram_range=(1, 2), min_df=1)
        X2 = vec2.fit_transform(self.train_corpus).toarray()

        np.testing.assert_array_almost_equal(X1, X2)


class TestLabelIntegrity(unittest.TestCase):
    """Test binary label mapping and schema constraints."""

    def test_label_mapping(self) -> None:
        """Verify exact integer mapping for SAFE and VULNERABLE."""
        self.assertEqual(LABEL_TO_INT["SAFE"], 0)
        self.assertEqual(LABEL_TO_INT["VULNERABLE"], 1)
        self.assertEqual(INT_TO_LABEL[0], "SAFE")
        self.assertEqual(INT_TO_LABEL[1], "VULNERABLE")

    def test_invalid_label_fails(self) -> None:
        """Verify lookup failure on unexpected label."""
        with self.assertRaises(KeyError):
            _ = LABEL_TO_INT["UNKNOWN_EXPLOIT"]


class TestBaselineClassifiers(unittest.TestCase):
    """Test model creation, training, prediction, and serialization."""

    def setUp(self) -> None:
        self.X_train = [
            "os.system(user_input)",
            "subprocess.Popen(cmd, shell=True)",
            "cursor.execute('SELECT * FROM t WHERE id=' + uid)",
            "safe_math = math.sqrt(16)",
            "return render_template('index.html', title='Home')",
            "logger.info('User successfully logged in')",
        ]
        self.y_train = [1, 1, 1, 0, 0, 0]  # 3 vulnerable, 3 safe

        self.X_test = [
            "os.popen(malicious_code)",
            "result = 2 + 2",
        ]
        self.y_test = [1, 0]

    def _test_pipeline(self, model_instance: Any, feature_type: str = "word") -> None:
        """Helper to test training, prediction, and joblib round-trip."""
        vec = build_word_tfidf(min_df=1) if feature_type == "word" else build_char_tfidf(min_df=1)
        pipeline = Pipeline([("tfidf", vec), ("classifier", model_instance)])

        # Train
        pipeline.fit(self.X_train, self.y_train)

        # Predict
        preds = pipeline.predict(self.X_test)
        self.assertEqual(len(preds), len(self.X_test))
        for p in preds:
            self.assertIn(p, (0, 1))

        # Test joblib persistence
        with tempfile.NamedTemporaryFile(suffix=".joblib", delete=False) as tmp:
            tmp_path = Path(tmp.name)

        try:
            joblib.dump(pipeline, tmp_path)
            loaded_pipeline = joblib.load(tmp_path)
            loaded_preds = loaded_pipeline.predict(self.X_test)
            np.testing.assert_array_equal(preds, loaded_preds)
        finally:
            if tmp_path.exists():
                tmp_path.unlink()

    def test_logistic_regression(self) -> None:
        """Verify Logistic Regression trains and serializes cleanly."""
        clf = create_logistic_regression(C=1.0, max_iter=200, random_state=42)
        self._test_pipeline(clf, feature_type="word")

    def test_linear_svm(self) -> None:
        """Verify Linear SVM trains and serializes cleanly."""
        clf = create_linear_svm(C=1.0, max_iter=200, random_state=42)
        self._test_pipeline(clf, feature_type="char")

    def test_random_forest(self) -> None:
        """Verify Random Forest trains and serializes cleanly."""
        clf = create_random_forest(n_estimators=10, random_state=42)
        self._test_pipeline(clf, feature_type="word")

    def test_majority_baseline(self) -> None:
        """Verify Majority Dummy Classifier always predicts train mode."""
        dummy = create_majority_baseline()
        vec = build_word_tfidf(min_df=1)
        pipeline = Pipeline([("tfidf", vec), ("classifier", dummy)])
        pipeline.fit(self.X_train + ["another_vuln()"], self.y_train + [1])
        preds = pipeline.predict(self.X_test)
        self.assertTrue((preds == 1).all())


class TestMetricsCalculation(unittest.TestCase):
    """Test cybersecurity and classification metric calculations."""

    def test_perfect_predictions(self) -> None:
        """Verify metrics on 100% accurate predictions."""
        y_true = [0, 0, 1, 1]
        y_pred = [0, 0, 1, 1]
        m = calculate_metrics(y_true, y_pred)

        self.assertEqual(m.accuracy, 1.0)
        self.assertEqual(m.precision, 1.0)
        self.assertEqual(m.recall, 1.0)
        self.assertEqual(m.f1, 1.0)
        self.assertEqual(m.false_negative_rate, 0.0)
        self.assertEqual(m.false_positive_rate, 0.0)
        self.assertEqual(m.true_negatives, 2)
        self.assertEqual(m.true_positives, 2)
        self.assertEqual(m.false_positives, 0)
        self.assertEqual(m.false_negatives, 0)

    def test_confusion_matrix_and_rates(self) -> None:
        """Verify exact calculation of FNR and FPR on mixed predictions."""
        # 4 samples:
        # Index 0: True Safe (0), Pred Safe (0) -> TN
        # Index 1: True Safe (0), Pred Vuln (1) -> FP
        # Index 2: True Vuln (1), Pred Safe (0) -> FN
        # Index 3: True Vuln (1), Pred Vuln (1) -> TP
        y_true = [0, 0, 1, 1]
        y_pred = [0, 1, 0, 1]
        m = calculate_metrics(y_true, y_pred)

        self.assertEqual(m.true_negatives, 1)
        self.assertEqual(m.false_positives, 1)
        self.assertEqual(m.false_negatives, 1)
        self.assertEqual(m.true_positives, 1)

        # FPR = FP / (FP + TN) = 1 / 2 = 0.5
        self.assertEqual(m.false_positive_rate, 0.5)
        # FNR = FN / (FN + TP) = 1 / 2 = 0.5
        self.assertEqual(m.false_negative_rate, 0.5)

    def test_all_safe_predicted(self) -> None:
        """Verify edge case where model predicts 0 positive instances."""
        y_true = [0, 1]
        y_pred = [0, 0]  # zero positive predictions
        m = calculate_metrics(y_true, y_pred)

        self.assertEqual(m.true_negatives, 1)
        self.assertEqual(m.false_negatives, 1)
        self.assertEqual(m.false_positives, 0)
        self.assertEqual(m.true_positives, 0)
        self.assertEqual(m.precision, 0.0)
        self.assertEqual(m.recall, 0.0)
        self.assertEqual(m.false_negative_rate, 1.0)


class TestAntiLeakageAndDataLoader(unittest.TestCase):
    """Test data loader integrity checks and metadata leakage isolation."""

    def test_metadata_isolation(self) -> None:
        """Verify that metadata fields are strictly separated from code input."""
        loader = ExperimentDataLoader()
        train_p, val_p, test_p = loader.load_all_splits()

        # Code lists must only contain strings
        for split in [train_p, val_p, test_p]:
            for code_snippet in split.code:
                self.assertIsInstance(code_snippet, str)
                # Must be actual code, not serialized JSON or metadata strings
                self.assertNotIn("paired_sample_id", code_snippet)
                self.assertNotIn("code_hash_sha256", code_snippet)

            # Labels must be integer 0 or 1
            for lbl in split.labels:
                self.assertIn(lbl, (0, 1))

            # Metadata DataFrame must not contain the raw code column
            self.assertNotIn("code", split.metadata.columns)
            self.assertIn("repository_id", split.metadata.columns)
            self.assertIn("cwe_id", split.metadata.columns)

    def test_zero_leakage_invariants(self) -> None:
        """Verify pre-flight assertion passes on frozen partitions."""
        loader = ExperimentDataLoader()
        report = loader.verify_integrity()
        self.assertTrue(report["zero_repo_leakage"])
        self.assertTrue(report["zero_hash_overlap"])
        self.assertTrue(report["atomic_pair_binding"])


class TestEdgeCases(unittest.TestCase):
    """Test edge cases such as empty strings, single-line functions, and rare tokens."""

    def test_unseen_tokens_and_empty_code(self) -> None:
        """Verify vectorizer and model handle empty strings and novel tokens without crash."""
        vec = build_word_tfidf(min_df=1)
        clf = create_logistic_regression(random_state=42)
        pipeline = Pipeline([("tfidf", vec), ("classifier", clf)])

        train_texts = ["def foo(): pass", "def bar(): return 1"]
        train_labels = [0, 1]
        pipeline.fit(train_texts, train_labels)

        # Evaluate on extreme edge cases: empty string, whitespace only, novel tokens
        test_edge_texts = ["", "   \n\t  ", "def completely_unknown_token_xyz_9999(): pass"]
        preds = pipeline.predict(test_edge_texts)
        self.assertEqual(len(preds), 3)
        for p in preds:
            self.assertIn(p, (0, 1))


if __name__ == "__main__":
    unittest.main()
