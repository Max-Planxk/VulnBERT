"""Master experiment runner for Phase 4: Advanced Code Representation & Structural ML.

Executes:
1. Pre-flight integrity checks on frozen dataset (zero repository leakage, zero hash collisions).
2. Export machine-readable feature schema (AST, complexity, security APIs).
3. Controlled Ablation Study:
   - Ablation A: Pure Word TF-IDF baseline reproduction
   - Ablation B: AST node distribution counts only (46 features)
   - Ablation C: Security-relevant API invocations only (42 features)
   - Ablation D: AST nodes + complexity metrics (58 features)
   - Ablation E: Word TF-IDF + AST nodes + complexity metrics
   - Ablation F: Full Fusion (Word TF-IDF + AST + Complexity + Security APIs)
4. Evaluation across classical models: Linear SVM, Logistic Regression, Random Forest.
5. Strict Anti-Leakage Protocol: Train-only vectorization and scaling; single-pass test evaluation.
6. Synthetic control suite sanity check.
7. Persistence of machine-readable artifacts, confusion matrices, linear feature importances,
   error analysis, and Phase 4 manifest.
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
from ml.evaluation.reports import plot_confusion_matrix
from ml.experiments.data_loader import INT_TO_LABEL, ExperimentDataLoader
from ml.features.ast_features import PythonASTFeatureExtractor
from ml.features.fusion import StructuralFeatureFusion
from ml.models.baseline_classifiers import get_model

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("Phase4Structural")


def compute_file_sha256(filepath: Path) -> str:
    """Compute SHA-256 hash of a file."""
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_config(config_path: str = "configs/phase4_structural.yaml") -> Dict[str, Any]:
    """Load Phase 4 YAML configuration."""
    p = Path(config_path)
    if not p.exists():
        raise FileNotFoundError(f"Configuration file not found: {p}")
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_software_versions() -> Dict[str, str]:
    """Capture runtime environment versions."""
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "scikit-learn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "joblib": joblib.__version__,
    }


def extract_fused_linear_features(
    fusion_step: StructuralFeatureFusion,
    classifier: Any,
    top_k: int = 20,
) -> Dict[str, List[Tuple[str, float]]]:
    """Extract top positive and negative coefficients from linear classifiers."""
    if not hasattr(classifier, "coef_"):
        return {"top_vulnerable_features": [], "top_safe_features": []}

    feature_names = fusion_step.get_feature_names_out()
    coef = classifier.coef_[0]

    top_pos_idx = np.argsort(coef)[-top_k:][::-1]
    top_neg_idx = np.argsort(coef)[:top_k]

    top_vuln = [(str(feature_names[i]), float(round(coef[i], 4))) for i in top_pos_idx]
    top_safe = [(str(feature_names[i]), float(round(coef[i], 4))) for i in top_neg_idx]

    return {
        "top_vulnerable_features": top_vuln,
        "top_safe_features": top_safe,
    }


MODELS_TO_EVALUATE = ["linear_svm", "logistic_regression", "random_forest"]


def run_phase4_benchmark(config_path: str = "configs/phase4_structural.yaml") -> Dict[str, Any]:
    """Execute complete Phase 4 structural ML ablation benchmark."""
    start_time = time.time()
    config = load_config(config_path)
    random_seed = config.get("random_seed", 42)
    output_dir = Path(config.get("output_dir", "experiments/phase4"))

    # Establish output directory structure
    results_dir = output_dir / "results"
    models_dir = output_dir / "models"
    reports_dir = output_dir / "reports"
    features_dir = output_dir / "features"
    cm_dir = reports_dir / "confusion_matrices"

    for d in [results_dir, models_dir, reports_dir, features_dir, cm_dir]:
        d.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 80)
    logger.info("STARTING PHASE 4: ADVANCED CODE REPRESENTATION & STRUCTURAL ML")
    logger.info("=" * 80)

    # 1. Dataset Integrity Verification
    logger.info("Step 1: Performing pre-flight dataset integrity checks...")
    loader = ExperimentDataLoader()
    integrity_report = loader.verify_integrity()
    logger.info(
        f"Integrity verified: Train={integrity_report['train_samples']} ({integrity_report['train_repos']} repos), "
        f"Val={integrity_report['val_samples']} ({integrity_report['val_repos']} repos), "
        f"Test={integrity_report['test_samples']} ({integrity_report['test_repos']} repos)"
    )

    dataset_hashes = {
        "manifest_json": compute_file_sha256(Path("data/processed/manifest.json")),
        "train_parquet": compute_file_sha256(loader.train_path),
        "val_parquet": compute_file_sha256(loader.val_path),
        "test_parquet": compute_file_sha256(loader.test_path),
        "synthetic_control_parquet": compute_file_sha256(loader.control_path),
    }

    train_part, val_part, test_part = loader.load_all_splits()
    ctrl_part = loader.load_control_suite()

    # 2. Export Feature Schema Artifact
    logger.info("Step 2: Exporting machine-readable feature schema...")
    full_extractor = PythonASTFeatureExtractor()
    feature_schema = full_extractor.get_feature_schema()
    schema_path = features_dir / "feature_schema.json"
    with open(schema_path, "w", encoding="utf-8") as f:
        json.dump(feature_schema, f, indent=2)
    logger.info(f"Feature schema ({len(feature_schema)} features) saved to {schema_path}")

    # 3. Controlled Ablation Experiments
    logger.info("\nStep 3: Running controlled ablation experiments...")
    ablation_defs = config.get("ablation_experiments", [])
    val_records: List[Dict[str, Any]] = []
    test_records: List[Dict[str, Any]] = []
    control_records: List[Dict[str, Any]] = []
    feature_importance_dict: Dict[str, Any] = {}
    test_error_analysis: Dict[str, List[Dict[str, Any]]] = {}

    software_versions = get_software_versions()

    for ablation in ablation_defs:
        ablation_id = ablation["id"]
        mode = ablation["mode"]
        tfidf_type = ablation.get("tfidf_type", "word")
        desc = ablation["description"]

        logger.info(f"\n>>> Running Ablation: {ablation_id} ({desc}) <<<")

        for model_name in MODELS_TO_EVALUATE:
            run_id = f"{ablation_id}_{model_name}"
            logger.info(f"--- Training {model_name.upper()} on {mode} ---")

            # Initialize coupled fusion transformer
            fusion = StructuralFeatureFusion(
                mode=mode,
                tfidf_type=tfidf_type,
                tfidf_config=config.get("tfidf", {}),
            )

            # Initialize classifier
            clf = get_model(model_name, config.get("models", {}), random_state=random_seed)

            # Couple into scikit-learn Pipeline (enforces train-only fit, transform-only eval)
            pipeline = Pipeline([
                ("features", fusion),
                ("classifier", clf),
            ])

            # Train on training partition ONLY
            t0 = time.time()
            pipeline.fit(train_part.code, train_part.labels)
            train_duration = round(time.time() - t0, 4)

            # Count active features
            feature_step = pipeline.named_steps["features"]
            fitted_clf = pipeline.named_steps["classifier"]
            num_features = len(feature_step.get_feature_names_out())

            # Evaluate on Validation
            val_pred = pipeline.predict(val_part.code)
            val_metrics = calculate_metrics(val_part.labels, val_pred)

            val_entry = {
                "run_id": run_id,
                "ablation_id": ablation_id,
                "mode": mode,
                "model": model_name,
                "split": "validation",
                "train_samples": len(train_part),
                "eval_samples": len(val_part),
                "feature_count": num_features,
                "train_runtime_seconds": train_duration,
                "random_seed": random_seed,
                **val_metrics.to_dict(),
            }
            val_records.append(val_entry)

            # Evaluate on Test (single-pass untouched evaluation)
            test_pred = pipeline.predict(test_part.code)
            test_metrics = calculate_metrics(test_part.labels, test_pred)

            test_entry = {
                "run_id": run_id,
                "ablation_id": ablation_id,
                "mode": mode,
                "model": model_name,
                "split": "test",
                "train_samples": len(train_part),
                "eval_samples": len(test_part),
                "feature_count": num_features,
                "train_runtime_seconds": train_duration,
                "random_seed": random_seed,
                **test_metrics.to_dict(),
            }
            test_records.append(test_entry)

            logger.info(
                f"[{model_name.upper()}] Test Acc={test_metrics.accuracy:.4f}, "
                f"Prec={test_metrics.precision:.4f}, Rec={test_metrics.recall:.4f}, "
                f"F1={test_metrics.f1:.4f}, MacroF1={test_metrics.macro_f1:.4f}, "
                f"FNR={test_metrics.false_negative_rate:.4f}"
            )

            # Plot test confusion matrix
            test_cm = np.array([
                [test_metrics.true_negatives, test_metrics.false_positives],
                [test_metrics.false_negatives, test_metrics.true_positives],
            ])
            plot_confusion_matrix(
                test_cm,
                title=f"Test CM: {run_id}",
                output_path=str(cm_dir / f"{run_id}_test.png"),
            )

            # Extract linear features for Linear SVM and Logistic Regression
            if hasattr(fitted_clf, "coef_"):
                top_feats = extract_fused_linear_features(feature_step, fitted_clf, top_k=20)
                feature_importance_dict[run_id] = top_feats

            # Extract test error analysis
            test_scores = None
            if hasattr(fitted_clf, "predict_proba"):
                test_scores = pipeline.predict_proba(test_part.code)[:, 1]
            elif hasattr(fitted_clf, "decision_function"):
                test_scores = pipeline.decision_function(test_part.code)

            model_errors = []
            for idx in range(len(test_part)):
                true_y = test_part.labels[idx]
                pred_y = test_pred[idx]
                if true_y != pred_y:
                    meta_row = test_part.metadata.iloc[idx].to_dict()
                    clean_meta = {k: (None if pd.isna(v) else v) for k, v in meta_row.items()}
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
            test_error_analysis[run_id] = model_errors

            # Evaluate on Synthetic Control Suite
            ctrl_pred = pipeline.predict(ctrl_part.code)
            ctrl_metrics = calculate_metrics(ctrl_part.labels, ctrl_pred)
            ctrl_entry = {
                "run_id": run_id,
                "ablation_id": ablation_id,
                "mode": mode,
                "model": model_name,
                "split": "synthetic_control",
                "eval_samples": len(ctrl_part),
                **ctrl_metrics.to_dict(),
            }
            control_records.append(ctrl_entry)

            # Persist model pipeline
            model_save_path = models_dir / f"{run_id}.joblib"
            joblib.dump(pipeline, model_save_path)

    # 4. Save Machine-Readable Experiment Results
    logger.info("\nStep 4: Exporting Phase 4 benchmark artifacts...")
    all_results = {
        "validation_results": val_records,
        "test_results": test_records,
        "synthetic_control_results": control_records,
    }
    with open(results_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    pd.DataFrame(test_records).to_csv(results_dir / "results.csv", index=False)
    logger.info(f"Results saved to {results_dir / 'results.json'} and {results_dir / 'results.csv'}")

    with open(reports_dir / "feature_importance.json", "w", encoding="utf-8") as f:
        json.dump(feature_importance_dict, f, indent=2)
    logger.info(f"Feature importance saved to {reports_dir / 'feature_importance.json'}")

    with open(reports_dir / "error_analysis.json", "w", encoding="utf-8") as f:
        json.dump(test_error_analysis, f, indent=2)
    logger.info(f"Error analysis saved to {reports_dir / 'error_analysis.json'}")

    with open(reports_dir / "control_sanity_check.json", "w", encoding="utf-8") as f:
        json.dump(control_records, f, indent=2)
    logger.info(f"Control sanity check saved to {reports_dir / 'control_sanity_check.json'}")

    # Create focused Ablation Summary Table (Linear SVM comparison)
    linear_svm_records = [r for r in test_records if r["model"] == "linear_svm"]
    ablation_summary = [
        {
            "ablation_id": r["ablation_id"],
            "representation": r["mode"],
            "feature_count": r["feature_count"],
            "accuracy": r["accuracy"],
            "precision": r["precision"],
            "recall": r["recall"],
            "f1": r["f1"],
            "macro_f1": r["macro_f1"],
            "false_negative_rate": r["false_negative_rate"],
            "false_positive_rate": r["false_positive_rate"],
        }
        for r in linear_svm_records
    ]
    with open(reports_dir / "ablation_summary.json", "w", encoding="utf-8") as f:
        json.dump(ablation_summary, f, indent=2)
    logger.info(f"Ablation summary saved to {reports_dir / 'ablation_summary.json'}")

    # 5. Create Phase 4 Manifest
    total_duration = round(time.time() - start_time, 2)
    manifest = {
        "phase": "Phase 4: Advanced Code Representation & Structural ML",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_runtime_seconds": total_duration,
        "random_seed": random_seed,
        "software_versions": software_versions,
        "dataset_integrity": integrity_report,
        "dataset_hashes": dataset_hashes,
        "ablations_executed": len(ablation_defs),
        "total_models_evaluated": len(test_records),
        "artifacts": {
            "results_json": str(results_dir / "results.json"),
            "results_csv": str(results_dir / "results.csv"),
            "feature_schema": str(schema_path),
            "ablation_summary": str(reports_dir / "ablation_summary.json"),
            "feature_importance": str(reports_dir / "feature_importance.json"),
            "error_analysis": str(reports_dir / "error_analysis.json"),
            "control_sanity_check": str(reports_dir / "control_sanity_check.json"),
            "confusion_matrices_dir": str(cm_dir),
            "models_dir": str(models_dir),
        },
    }
    with open(output_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    logger.info(f"Phase 4 manifest created at {output_dir / 'manifest.json'}")

    # 6. Terminal Summary Tables
    logger.info("\n" + "=" * 105)
    logger.info("PHASE 4 ABLATION BENCHMARK SUMMARY (LINEAR SVM COMPARISON)")
    logger.info("=" * 105)
    ablation_df = pd.DataFrame(ablation_summary)
    print(ablation_df.to_string(index=False))

    logger.info("\n" + "=" * 105)
    logger.info("PHASE 4 COMPLETE TEST SET BENCHMARK RESULTS (ALL MODELS & ABLATIONS)")
    logger.info("=" * 105)
    cols = ["run_id", "accuracy", "precision", "recall", "f1", "macro_f1", "false_negative_rate", "false_positive_rate"]
    print(pd.DataFrame(test_records)[cols].to_string(index=False))
    logger.info("=" * 105)
    logger.info("PHASE 4 BENCHMARK COMPLETED SUCCESSFULLY.")

    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Phase 4 Structural ML Benchmark")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/phase4_structural.yaml",
        help="Path to Phase 4 YAML configuration",
    )
    args = parser.parse_args()
    run_phase4_benchmark(config_path=args.config)
