"""Master experiment runner for Phase 3 classical ML baselines.

Executes:
1. Pre-flight integrity verification on frozen datasets (leakage & overlap checks).
2. Word & Character TF-IDF feature extraction.
3. Baseline classifier training (Logistic Regression, Linear SVM, Random Forest, Majority).
4. Validation-set comparison and evaluation.
5. Final test-set evaluation (evaluated once on frozen configurations).
6. Synthetic control dataset sanity check (isolated separate benchmark).
7. Artifact serialization: joblib models, confusion matrices, metrics CSV/JSON,
   linear feature importance, test error analysis, and Phase 3 manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
import sklearn
import yaml
from sklearn.pipeline import Pipeline

from ml.evaluation.metrics import calculate_metrics
from ml.evaluation.reports import extract_top_features, plot_confusion_matrix
from ml.experiments.data_loader import INT_TO_LABEL, ExperimentDataLoader
from ml.features.tfidf import get_vectorizer
from ml.models.baseline_classifiers import get_model

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("Phase3Baselines")


def compute_file_sha256(filepath: Path) -> str:
    """Compute SHA-256 hash of a file."""
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_config(config_path: str = "configs/phase3_baselines.yaml") -> Dict[str, Any]:
    """Load Phase 3 baseline configuration from YAML file."""
    p = Path(config_path)
    if not p.exists():
        raise FileNotFoundError(f"Configuration file not found: {p}")
    with open(p, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config


def get_software_versions() -> Dict[str, str]:
    """Capture runtime environment software versions for reproducibility."""
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "scikit-learn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "joblib": joblib.__version__,
    }


EXPERIMENT_MATRIX = [
    {
        "experiment_id": "word_tfidf_majority",
        "feature_type": "word",
        "model_name": "majority",
        "description": "Majority Class Dummy Baseline (Word TF-IDF context)",
    },
    {
        "experiment_id": "word_tfidf_logistic_regression",
        "feature_type": "word",
        "model_name": "logistic_regression",
        "description": "Word-level TF-IDF (1-2 ngrams) + Logistic Regression (balanced)",
    },
    {
        "experiment_id": "word_tfidf_linear_svm",
        "feature_type": "word",
        "model_name": "linear_svm",
        "description": "Word-level TF-IDF (1-2 ngrams) + Linear SVM (balanced)",
    },
    {
        "experiment_id": "word_tfidf_random_forest",
        "feature_type": "word",
        "model_name": "random_forest",
        "description": "Word-level TF-IDF (1-2 ngrams) + Random Forest (300 trees, balanced)",
    },
    {
        "experiment_id": "char_tfidf_logistic_regression",
        "feature_type": "char",
        "model_name": "logistic_regression",
        "description": "Character-level TF-IDF (3-5 ngrams) + Logistic Regression (balanced)",
    },
    {
        "experiment_id": "char_tfidf_linear_svm",
        "feature_type": "char",
        "model_name": "linear_svm",
        "description": "Character-level TF-IDF (3-5 ngrams) + Linear SVM (balanced)",
    },
    {
        "experiment_id": "char_tfidf_random_forest",
        "feature_type": "char",
        "model_name": "random_forest",
        "description": "Character-level TF-IDF (3-5 ngrams) + Random Forest (300 trees, balanced)",
    },
]


def run_all_baselines(config_path: str = "configs/phase3_baselines.yaml") -> Dict[str, Any]:
    """Execute the complete Phase 3 baseline benchmark pipeline."""
    start_time = time.time()
    config = load_config(config_path)
    random_seed = config.get("random_seed", 42)
    output_dir = Path(config.get("output_dir", "experiments/phase3"))

    # Establish output directory structure
    results_dir = output_dir / "results"
    models_dir = output_dir / "models"
    reports_dir = output_dir / "reports"
    cm_dir = reports_dir / "confusion_matrices"

    for d in [results_dir, models_dir, reports_dir, cm_dir]:
        d.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 70)
    logger.info("STARTING PHASE 3: CLASSICAL ML BASELINES BENCHMARK")
    logger.info("=" * 70)

    # 1. Dataset Integrity Verification
    logger.info("Step 1: Performing pre-flight dataset integrity checks...")
    loader = ExperimentDataLoader()
    integrity_report = loader.verify_integrity()
    logger.info(
        f"Integrity verified: Train={integrity_report['train_samples']} ({integrity_report['train_repos']} repos), "
        f"Val={integrity_report['val_samples']} ({integrity_report['val_repos']} repos), "
        f"Test={integrity_report['test_samples']} ({integrity_report['test_repos']} repos)"
    )
    logger.info("Zero repository leakage confirmed across all partition boundaries.")
    logger.info("Zero code hash collision confirmed across all partition boundaries.")
    logger.info("Atomic vulnerable/fixed pair binding confirmed.")

    # Compute checksums of input datasets
    dataset_hashes = {
        "manifest_json": compute_file_sha256(Path("data/processed/manifest.json")),
        "train_parquet": compute_file_sha256(loader.train_path),
        "val_parquet": compute_file_sha256(loader.val_path),
        "test_parquet": compute_file_sha256(loader.test_path),
        "synthetic_control_parquet": compute_file_sha256(loader.control_path),
    }

    # Load partitions
    train_part, val_part, test_part = loader.load_all_splits()
    ctrl_part = loader.load_control_suite()

    # 2. Iterate Experiment Matrix
    logger.info("\nStep 2: Training and evaluating baseline models...")
    val_records: List[Dict[str, Any]] = []
    test_records: List[Dict[str, Any]] = []
    fitted_pipelines: Dict[str, Pipeline] = {}
    feature_importance_dict: Dict[str, Any] = {}
    test_error_analysis: Dict[str, List[Dict[str, Any]]] = {}
    control_records: List[Dict[str, Any]] = []

    software_versions = get_software_versions()

    for exp_def in EXPERIMENT_MATRIX:
        exp_id = exp_def["experiment_id"]
        feat_type = exp_def["feature_type"]
        model_name = exp_def["model_name"]
        desc = exp_def["description"]

        logger.info(f"--- Running Experiment: {exp_id} ---")
        logger.info(f"Configuration: {desc}")

        # Build fresh vectorizer and model
        vec = get_vectorizer(feat_type, config.get("tfidf", {}))
        clf = get_model(model_name, config.get("models", {}), random_state=random_seed)

        # Couple into sklearn Pipeline (guarantees train-only fit, transform-only eval)
        pipeline = Pipeline([
            ("tfidf", vec),
            ("classifier", clf),
        ])

        # Step 2A: Train on training split ONLY
        t0 = time.time()
        pipeline.fit(train_part.code, train_part.labels)
        train_duration = round(time.time() - t0, 4)

        fitted_pipelines[exp_id] = pipeline
        fitted_vec = pipeline.named_steps["tfidf"]
        fitted_clf = pipeline.named_steps["classifier"]
        vocab_size = len(fitted_vec.vocabulary_) if hasattr(fitted_vec, "vocabulary_") else 0

        # Step 2B: Validation Evaluation (for configuration comparison)
        val_pred = pipeline.predict(val_part.code)
        val_metrics = calculate_metrics(val_part.labels, val_pred)

        # Plot validation confusion matrix
        val_cm = np.array([
            [val_metrics.true_negatives, val_metrics.false_positives],
            [val_metrics.false_negatives, val_metrics.true_positives],
        ])
        plot_confusion_matrix(
            val_cm,
            title=f"Validation CM: {exp_id}",
            output_path=str(cm_dir / f"{exp_id}_val.png"),
        )

        val_entry = {
            "experiment_id": exp_id,
            "feature_type": feat_type,
            "model": model_name,
            "split": "validation",
            "train_samples": len(train_part),
            "eval_samples": len(val_part),
            "feature_count": vocab_size,
            "train_runtime_seconds": train_duration,
            "random_seed": random_seed,
            **val_metrics.to_dict(),
        }
        val_records.append(val_entry)
        logger.info(
            f"Validation Results: Acc={val_metrics.accuracy:.4f}, "
            f"Prec={val_metrics.precision:.4f}, Rec={val_metrics.recall:.4f}, "
            f"F1={val_metrics.f1:.4f}, MacroF1={val_metrics.macro_f1:.4f}, "
            f"FNR={val_metrics.false_negative_rate:.4f}"
        )

        # Step 2C: Final Test Evaluation (Evaluated on frozen pipeline)
        test_pred = pipeline.predict(test_part.code)
        test_metrics = calculate_metrics(test_part.labels, test_pred)

        # Plot test confusion matrix
        test_cm = np.array([
            [test_metrics.true_negatives, test_metrics.false_positives],
            [test_metrics.false_negatives, test_metrics.true_positives],
        ])
        plot_confusion_matrix(
            test_cm,
            title=f"Test CM: {exp_id}",
            output_path=str(cm_dir / f"{exp_id}_test.png"),
        )

        # Model decision scores/probabilities for error analysis
        test_scores: Optional[np.ndarray] = None
        if hasattr(fitted_clf, "predict_proba"):
            test_scores = pipeline.predict_proba(test_part.code)[:, 1]
        elif hasattr(fitted_clf, "decision_function"):
            test_scores = pipeline.decision_function(test_part.code)

        test_entry = {
            "experiment_id": exp_id,
            "feature_type": feat_type,
            "model": model_name,
            "split": "test",
            "train_samples": len(train_part),
            "eval_samples": len(test_part),
            "feature_count": vocab_size,
            "train_runtime_seconds": train_duration,
            "random_seed": random_seed,
            **test_metrics.to_dict(),
        }
        test_records.append(test_entry)

        # Extract top linear features if available
        if hasattr(fitted_clf, "coef_"):
            top_feats = extract_top_features(fitted_vec, fitted_clf, top_k=20)
            feature_importance_dict[exp_id] = top_feats

        # Detailed Test Error Analysis (False Positives and False Negatives)
        model_errors = []
        for idx in range(len(test_part)):
            true_y = test_part.labels[idx]
            pred_y = test_pred[idx]
            if true_y != pred_y:
                meta_row = test_part.metadata.iloc[idx].to_dict()
                # Clean NaNs for JSON serialization
                clean_meta = {
                    k: (None if pd.isna(v) else v) for k, v in meta_row.items()
                }
                score_val = float(round(test_scores[idx], 4)) if test_scores is not None else None
                error_item = {
                    "sample_id": test_part.sample_ids[idx],
                    "error_type": "FALSE_POSITIVE" if pred_y == 1 else "FALSE_NEGATIVE",
                    "true_label": INT_TO_LABEL[true_y],
                    "predicted_label": INT_TO_LABEL[pred_y],
                    "decision_score": score_val,
                    "repository_id": clean_meta.get("repository_id"),
                    "cwe_id": clean_meta.get("cwe_id"),
                    "category": clean_meta.get("category"),
                    "commit_hash": clean_meta.get("commit_hash"),
                    "code_preview": test_part.code[idx][:250],
                }
                model_errors.append(error_item)
        test_error_analysis[exp_id] = model_errors

        # Step 2D: Synthetic Control Suite Evaluation (Isolated sanity check)
        ctrl_pred = pipeline.predict(ctrl_part.code)
        ctrl_metrics = calculate_metrics(ctrl_part.labels, ctrl_pred)
        ctrl_entry = {
            "experiment_id": exp_id,
            "feature_type": feat_type,
            "model": model_name,
            "split": "synthetic_control",
            "eval_samples": len(ctrl_part),
            **ctrl_metrics.to_dict(),
        }
        control_records.append(ctrl_entry)

        # Step 2E: Serialize Model Pipeline (vectorizer + classifier)
        model_save_path = models_dir / f"{exp_id}.joblib"
        joblib.dump(pipeline, model_save_path)
        logger.info(f"Model pipeline serialized to {model_save_path}")

    # 3. Save Machine-Readable Experiment Results
    logger.info("\nStep 3: Exporting machine-readable benchmark artifacts...")
    all_results = {
        "validation_results": val_records,
        "test_results": test_records,
        "synthetic_control_results": control_records,
    }
    with open(results_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    # Save flat comparison CSV
    combined_df = pd.DataFrame(test_records)
    combined_df.to_csv(results_dir / "results.csv", index=False)
    logger.info(f"Results saved to {results_dir / 'results.json'} and {results_dir / 'results.csv'}")

    # Save feature importance analysis
    with open(reports_dir / "feature_importance.json", "w", encoding="utf-8") as f:
        json.dump(feature_importance_dict, f, indent=2)
    logger.info(f"Feature importance saved to {reports_dir / 'feature_importance.json'}")

    # Save error analysis
    with open(reports_dir / "error_analysis.json", "w", encoding="utf-8") as f:
        json.dump(test_error_analysis, f, indent=2)
    logger.info(f"Test error analysis saved to {reports_dir / 'error_analysis.json'}")

    # Save synthetic control report
    with open(reports_dir / "control_sanity_check.json", "w", encoding="utf-8") as f:
        json.dump(control_records, f, indent=2)
    logger.info(f"Synthetic control check saved to {reports_dir / 'control_sanity_check.json'}")

    # 4. Generate Phase 3 Manifest
    total_duration = round(time.time() - start_time, 2)
    manifest = {
        "phase": "Phase 3: Classical Machine Learning Baselines",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_runtime_seconds": total_duration,
        "random_seed": random_seed,
        "software_versions": software_versions,
        "dataset_integrity": integrity_report,
        "dataset_hashes": dataset_hashes,
        "experiments_executed": len(EXPERIMENT_MATRIX),
        "artifacts": {
            "results_json": str(results_dir / "results.json"),
            "results_csv": str(results_dir / "results.csv"),
            "feature_importance": str(reports_dir / "feature_importance.json"),
            "error_analysis": str(reports_dir / "error_analysis.json"),
            "control_sanity_check": str(reports_dir / "control_sanity_check.json"),
            "confusion_matrices_dir": str(cm_dir),
            "models_dir": str(models_dir),
        },
    }
    with open(output_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    logger.info(f"Phase 3 manifest created at {output_dir / 'manifest.json'}")

    # 5. Print Comparison Tables to Terminal
    logger.info("\n" + "=" * 95)
    logger.info("PHASE 3 FINAL TEST EVALUATION BENCHMARK SUMMARY")
    logger.info("=" * 95)
    summary_cols = [
        "experiment_id", "accuracy", "precision", "recall",
        "f1", "macro_f1", "vulnerability_recall", "false_negative_rate", "false_positive_rate"
    ]
    summary_table = pd.DataFrame(test_records)[summary_cols]
    print(summary_table.to_string(index=False))
    logger.info("=" * 95)
    logger.info("PHASE 3 BENCHMARK COMPLETED SUCCESSFULLY.")

    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Phase 3 Classical ML Baselines")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/phase3_baselines.yaml",
        help="Path to Phase 3 YAML config file",
    )
    args = parser.parse_args()
    run_all_baselines(config_path=args.config)
