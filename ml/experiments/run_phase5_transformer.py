"""Phase 5 Pipeline Execution: Pretrained Code Transformer for Semantic Vulnerability Detection.

Reproducible single command runner for Phase 5:
1. Frozen dataset integrity verification.
2. Hardware inspection (CUDA RTX 3050 6GB vs CPU fallback).
3. Token length distribution audit & selection of sequence length.
4. Class-weight computation strictly from training labels.
5. CodeBERT fine-tuning with validation-driven checkpoint selection.
6. Validation evaluation & optional threshold search.
7. Final untouched test set evaluation (evaluated exactly once).
8. Synthetic control evaluation.
9. Baseline cross-phase comparison (Phase 3 vs Phase 4 vs Phase 5).
10. Error analysis & Phase 4 vs Phase 5 error comparison.
11. Complete experiment manifest generation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import platform
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import yaml
from transformers import set_seed

from ml.evaluation.metrics import EvaluationMetrics, calculate_metrics
from ml.experiments.data_loader import ExperimentDataLoader
from ml.models.transformer_classifier import CodeTransformerClassifier, compute_class_weights
from ml.transformers.dataset import create_data_loaders
from ml.transformers.evaluation import TransformerEvaluator
from ml.transformers.tokenizer import CodeTokenizer, TokenLengthAuditor
from ml.transformers.training import TransformerTrainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("phase5_runner")


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hash of a file."""
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def seed_everything(seed: int = 42) -> None:
    """Set deterministic seeds across Python, NumPy, PyTorch, and Transformers."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    set_seed(seed)


def inspect_hardware() -> Dict[str, Any]:
    """Inspect environment, GPU availability, and VRAM resources."""
    cuda_avail = torch.cuda.is_available()
    hw_info: Dict[str, Any] = {
        "cuda_available": cuda_avail,
        "device_count": torch.cuda.device_count() if cuda_avail else 0,
        "device_name": torch.cuda.get_device_name(0) if cuda_avail else "CPU",
        "cuda_version": torch.version.cuda if cuda_avail else None,
        "pytorch_version": torch.__version__,
        "platform": platform.platform(),
        "python_version": platform.python_version(),
    }

    if cuda_avail:
        props = torch.cuda.get_device_properties(0)
        hw_info["total_vram_gb"] = round(props.total_memory / (1024**3), 2)
        hw_info["major_capability"] = props.major
        hw_info["minor_capability"] = props.minor
        logger.info(
            "CUDA available: %s (Total VRAM: %.2f GB, Capability: %d.%d)",
            hw_info["device_name"],
            hw_info["total_vram_gb"],
            props.major,
            props.minor,
        )
    else:
        logger.warning("CUDA is NOT available. Falling back to CPU execution.")

    return hw_info


def load_yaml_config(config_path: Path) -> Dict[str, Any]:
    """Load configuration YAML file."""
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_phase5(
    config_path: str = "configs/phase5_transformer.yaml",
    force_retrain: bool = False,
) -> Dict[str, Any]:
    """Execute complete Phase 5 pipeline."""
    start_time = time.time()
    logger.info("================================================================================")
    logger.info("STARTING PHASE 5: TRANSFORMER-BASED SEMANTIC VULNERABILITY DETECTION")
    logger.info("================================================================================")

    # 1. Configuration & Directories
    cfg_path = Path(config_path)
    config = load_yaml_config(cfg_path)
    seed = config.get("random_seed", 42)
    seed_everything(seed)

    output_dir = Path(config.get("output_dir", "experiments/phase5"))
    models_dir = output_dir / "models"
    reports_dir = output_dir / "reports"
    results_dir = output_dir / "results"
    predictions_dir = output_dir / "predictions"
    plots_dir = reports_dir / "plots"

    for d in [models_dir, reports_dir, results_dir, predictions_dir, plots_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # 2. Hardware Inspection & Device Setup
    hw_info = inspect_hardware()
    device = torch.device("cuda" if hw_info["cuda_available"] else "cpu")

    # 3. Frozen Dataset Loading & Pre-flight Integrity Verification
    logger.info("Loading frozen dataset partitions and verifying integrity invariants...")
    loader = ExperimentDataLoader(data_root="data")
    integrity_report = loader.verify_integrity()
    logger.info("Pre-flight dataset integrity verified: %s", integrity_report)

    train_part, val_part, test_part = loader.load_all_splits()
    control_part = None
    try:
        control_part = loader.load_control_suite()
        logger.info("Loaded synthetic control suite: %d samples", len(control_part))
    except Exception as exc:
        logger.warning("Could not load synthetic control suite: %s", exc)

    # 4. Tokenizer Loading & Token Length Audit
    model_cfg = config.get("model", {})
    tok_cfg = config.get("tokenization", {})
    pretrained_name = model_cfg.get("pretrained_model_name_or_path", "microsoft/codebert-base")
    max_length = tok_cfg.get("max_length", 256)

    logger.info("Initializing CodeTokenizer from '%s'...", pretrained_name)
    tokenizer = CodeTokenizer.from_pretrained(
        pretrained_model_name_or_path=pretrained_name,
        max_length=max_length,
    )

    token_audit_path = reports_dir / "token_length_analysis.json"
    auditor = TokenLengthAuditor(tokenizer)
    logger.info("Conducting token length distribution audit across partitions...")
    audit_report = auditor.audit_all_splits(
        train_code=train_part.code,
        val_code=val_part.code,
        test_code=test_part.code,
        control_code=control_part.code if control_part else None,
        selected_max_length=max_length,
        selection_rationale=(
            f"Selected max_length={max_length} preserves full code for the vast majority of functions "
            f"while guaranteeing safe memory limits on the 6 GB RTX 3050 Laptop GPU."
        ),
    )
    auditor.save_report(audit_report, token_audit_path)
    logger.info("Token length audit saved to %s", token_audit_path)
    logger.info(
        "Truncation stats: %d/%d (%.2f%%) samples truncated at max_length=%d",
        audit_report["truncation_summary"]["truncated_samples_count"],
        audit_report["truncation_summary"]["total_primary_samples"],
        audit_report["truncation_summary"]["truncated_samples_pct"],
        max_length,
    )

    # 5. DataLoaders Construction
    train_cfg = config.get("training", {})
    train_batch_size = train_cfg.get("per_device_train_batch_size", 2)
    eval_batch_size = train_cfg.get("per_device_eval_batch_size", 4)

    train_loader, val_loader, test_loader, control_loader = create_data_loaders(
        train_partition=train_part,
        val_partition=val_part,
        test_partition=test_part,
        control_partition=control_part,
        tokenizer=tokenizer,
        max_length=max_length,
        train_batch_size=train_batch_size,
        eval_batch_size=eval_batch_size,
    )

    # 6. Class Weight Calculation Strictly From Training Labels
    use_class_weighting = train_cfg.get("class_weighting", True)
    class_weights = None
    if use_class_weighting:
        class_weights = compute_class_weights(train_part.labels, device=device)

    # 7. Model Training & Validation Checkpoint Selection
    eval_cfg = config.get("evaluation", {})
    checkpoint_name = eval_cfg.get("checkpoint_dir_name", "codebert_seed42_best")
    best_checkpoint_path = models_dir / checkpoint_name

    model: CodeTransformerClassifier
    val_result: ModelEvaluationResult
    history_dict: Dict[str, Any] = {}

    if best_checkpoint_path.exists() and not force_retrain:
        logger.info("Found existing best checkpoint at %s. Loading without retraining.", best_checkpoint_path)
        model = CodeTransformerClassifier.load_checkpoint(best_checkpoint_path, device=device)
        # Re-evaluate validation set
        val_result = TransformerEvaluator.evaluate(
            model=model,
            data_loader=val_loader,
            device=device,
            split_name="validation",
            threshold=0.5,
        )
    else:
        logger.info("Initializing fresh model from '%s'...", pretrained_name)
        model = CodeTransformerClassifier(
            pretrained_model_name_or_path=pretrained_name,
            num_labels=2,
            class_weights=class_weights,
            classifier_dropout=model_cfg.get("classifier_dropout", 0.1),
        )

        trainer = TransformerTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            output_dir=output_dir,
            checkpoint_name=checkpoint_name,
            learning_rate=float(train_cfg.get("learning_rate", 2.0e-5)),
            num_epochs=int(train_cfg.get("num_train_epochs", 5)),
            gradient_accumulation_steps=int(train_cfg.get("gradient_accumulation_steps", 4)),
            weight_decay=float(train_cfg.get("weight_decay", 0.01)),
            warmup_ratio=float(train_cfg.get("warmup_ratio", 0.1)),
            max_grad_norm=float(train_cfg.get("max_grad_norm", 1.0)),
            adam_epsilon=float(train_cfg.get("adam_epsilon", 1.0e-8)),
            mixed_precision=bool(train_cfg.get("mixed_precision", True)),
            early_stopping=bool(eval_cfg.get("early_stopping", True)),
            early_stopping_metric=eval_cfg.get("early_stopping_metric", "macro_f1"),
            early_stopping_patience=int(eval_cfg.get("early_stopping_patience", 3)),
            early_stopping_mode=eval_cfg.get("early_stopping_mode", "max"),
        )

        model, val_result, history = trainer.train()
        history_dict = history.to_dict()

    # 8. Validation Threshold Tuning Analysis
    logger.info("Evaluating validation threshold dynamics...")
    best_thresh, tuned_val_result, thresh_map = TransformerEvaluator.tune_threshold(
        model=model,
        val_loader=val_loader,
        device=device,
        metric_name="macro_f1",
    )
    logger.info("Standard 0.5 Val Macro-F1: %.4f | Tuned (t=%.2f) Val Macro-F1: %.4f", val_result.metrics.macro_f1, best_thresh, tuned_val_result.metrics.macro_f1)

    val_metrics_payload = {
        "standard_threshold_0_5": val_result.to_dict(),
        "tuned_threshold": tuned_val_result.to_dict(),
        "threshold_sweep": thresh_map,
    }
    with open(results_dir / "validation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(val_metrics_payload, f, indent=2)

    # 9. FINAL TEST EVALUATION (Evaluated EXACTLY ONCE on frozen test split)
    logger.info("--------------------------------------------------------------------------------")
    logger.info("EVALUATING FINAL FROZEN TEST PARTITION (N=%d, SAFE=%d, VULN=%d)...", len(test_part), test_part.labels.count(0), test_part.labels.count(1))
    logger.info("--------------------------------------------------------------------------------")

    test_result_standard = TransformerEvaluator.evaluate(
        model=model,
        data_loader=test_loader,
        device=device,
        split_name="test",
        threshold=0.5,
    )

    test_result_tuned = TransformerEvaluator.evaluate(
        model=model,
        data_loader=test_loader,
        device=device,
        split_name="test_tuned",
        threshold=best_thresh,
    )

    logger.info(
        "Final Test (t=0.50): Acc=%.4f | Prec=%.4f | Vuln-Recall=%.4f | F1=%.4f | Macro-F1=%.4f | FPR=%.4f | FNR=%.4f",
        test_result_standard.metrics.accuracy,
        test_result_standard.metrics.precision,
        test_result_standard.metrics.vulnerability_recall,
        test_result_standard.metrics.f1,
        test_result_standard.metrics.macro_f1,
        test_result_standard.metrics.false_positive_rate,
        test_result_standard.metrics.false_negative_rate,
    )

    # Save Test Results & Predictions
    test_metrics_payload = {
        "standard_threshold_0_5": test_result_standard.to_dict(),
        "validation_tuned_threshold": test_result_tuned.to_dict(),
    }
    with open(results_dir / "test_results.json", "w", encoding="utf-8") as f:
        json.dump(test_metrics_payload, f, indent=2)

    test_pred_df = pd.DataFrame({
        "sample_id": test_result_standard.sample_ids,
        "true_label": test_result_standard.y_true,
        "pred_label_t05": test_result_standard.y_pred,
        "pred_label_tuned": test_result_tuned.y_pred,
        "prob_vulnerable": test_result_standard.probabilities,
    })
    test_pred_df.to_parquet(predictions_dir / "test_predictions.parquet", index=False)
    with open(predictions_dir / "test_predictions.json", "w", encoding="utf-8") as f:
        json.dump(test_pred_df.to_dict(orient="records"), f, indent=2)

    # 10. Synthetic Control Evaluation (Quarantined Sanity Suite)
    control_report: Dict[str, Any] = {}
    if control_loader is not None and control_part is not None:
        logger.info("Evaluating quarantined synthetic control suite (N=%d)...", len(control_part))
        control_result = TransformerEvaluator.evaluate(
            model=model,
            data_loader=control_loader,
            device=device,
            split_name="synthetic_control",
            threshold=0.5,
        )
        control_report = control_result.to_dict()
        with open(reports_dir / "synthetic_control_evaluation.json", "w", encoding="utf-8") as f:
            json.dump(control_report, f, indent=2)
        logger.info(
            "Synthetic Control: Acc=%.4f | Vuln-Recall=%.4f | FPR=%.4f | FNR=%.4f",
            control_result.metrics.accuracy,
            control_result.metrics.vulnerability_recall,
            control_result.metrics.false_positive_rate,
            control_result.metrics.false_negative_rate,
        )

    # 11. Error Analysis on Test Partition
    logger.info("Extracting error analysis for test partition...")
    test_errors = TransformerEvaluator.extract_error_analysis(
        eval_result=test_result_standard,
        metadata_df=test_part.metadata,
        code_list=test_part.code,
    )
    with open(reports_dir / "error_analysis.json", "w", encoding="utf-8") as f:
        json.dump(test_errors, f, indent=2)
    logger.info("Extracted %d test classification errors.", len(test_errors))

    # 12. Cross-Phase Error Comparison: Phase 4 RF vs Phase 5 CodeBERT
    p4_error_file = Path("experiments/phase4/reports/error_analysis.json")
    error_cmp_report = TransformerEvaluator.compare_phase4_vs_phase5_errors(
        phase4_error_file=p4_error_file,
        phase5_errors=test_errors,
        phase4_run_id="exp_f_full_fusion_word_random_forest",
    )
    with open(reports_dir / "error_comparison_phase4_vs_phase5.json", "w", encoding="utf-8") as f:
        json.dump(error_cmp_report, f, indent=2)
    logger.info(
        "Cross-phase error comparison: Fixed %d P4 FNs, Eliminated %d P4 FPs, Shared %d, New %d",
        error_cmp_report.get("summary", {}).get("phase4_false_negatives_fixed_by_codebert", 0),
        error_cmp_report.get("summary", {}).get("phase4_false_positives_eliminated_by_codebert", 0),
        error_cmp_report.get("summary", {}).get("persistent_shared_errors", 0),
        error_cmp_report.get("summary", {}).get("newly_introduced_transformer_errors", 0),
    )

    # 13. Phase Baseline Comparison (Phase 3 vs Phase 4 vs Phase 5)
    logger.info("Generating formal Phase 3 vs Phase 4 vs Phase 5 comparative report...")
    comparison_rows = []

    # Phase 3 baselines
    p3_csv = Path("experiments/phase3/results/results.csv")
    if p3_csv.exists():
        df_p3 = pd.read_csv(p3_csv)
        for _, row in df_p3.iterrows():
            if row["split"] == "test" and row["model"] in ["linear_svm", "random_forest"]:
                comparison_rows.append({
                    "phase": "Phase 3 (Lexical)",
                    "model": f"TF-IDF ({row['feature_type']}) + {row['model']}",
                    "representation": f"TF-IDF ({row['feature_type']})",
                    "accuracy": row["accuracy"],
                    "precision": row["precision"],
                    "vulnerable_recall": row["vulnerability_recall"],
                    "f1": row["f1"],
                    "macro_f1": row["macro_f1"],
                    "fnr": row["false_negative_rate"],
                    "fpr": row["false_positive_rate"],
                })

    # Phase 4 baselines
    p4_csv = Path("experiments/phase4/results/results.csv")
    if p4_csv.exists():
        df_p4 = pd.read_csv(p4_csv)
        for _, row in df_p4.iterrows():
            if row["split"] == "test" and row["run_id"] in [
                "exp_a_tfidf_word_baseline_linear_svm",
                "exp_f_full_fusion_word_linear_svm",
                "exp_f_full_fusion_word_random_forest",
            ]:
                comparison_rows.append({
                    "phase": "Phase 4 (Structural Fusion)",
                    "model": f"{row['ablation_id']} + {row['model']}",
                    "representation": row["mode"],
                    "accuracy": row["accuracy"],
                    "precision": row["precision"],
                    "vulnerable_recall": row["vulnerability_recall"],
                    "f1": row["f1"],
                    "macro_f1": row["macro_f1"],
                    "fnr": row["false_negative_rate"],
                    "fpr": row["false_positive_rate"],
                })

    # Phase 5 CodeBERT
    m5 = test_result_standard.metrics
    comparison_rows.append({
        "phase": "Phase 5 (Pretrained Transformer)",
        "model": "CodeBERT-base (Sequence Classifier, t=0.50)",
        "representation": "Subword BPE + Bidirectional Transformer",
        "accuracy": m5.accuracy,
        "precision": m5.precision,
        "vulnerable_recall": m5.vulnerability_recall,
        "f1": m5.f1,
        "macro_f1": m5.macro_f1,
        "fnr": m5.false_negative_rate,
        "fpr": m5.false_positive_rate,
    })

    if best_thresh != 0.5:
        m5_t = test_result_tuned.metrics
        comparison_rows.append({
            "phase": "Phase 5 (Pretrained Transformer)",
            "model": f"CodeBERT-base (Sequence Classifier, tuned t={best_thresh:.2f})",
            "representation": "Subword BPE + Bidirectional Transformer",
            "accuracy": m5_t.accuracy,
            "precision": m5_t.precision,
            "vulnerable_recall": m5_t.vulnerability_recall,
            "f1": m5_t.f1,
            "macro_f1": m5_t.macro_f1,
            "fnr": m5_t.false_negative_rate,
            "fpr": m5_t.false_positive_rate,
        })

    df_cmp = pd.DataFrame(comparison_rows)
    df_cmp.to_csv(reports_dir / "phase_comparison.csv", index=False)
    with open(reports_dir / "phase_comparison.json", "w", encoding="utf-8") as f:
        json.dump(comparison_rows, f, indent=2)

    # 14. Experiment Manifest Generation
    import tokenizers
    import transformers

    elapsed_time = round(time.time() - start_time, 2)
    manifest: Dict[str, Any] = {
        "phase": "Phase 5: Transformer-Based Semantic Vulnerability Detection",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_runtime_seconds": elapsed_time,
        "random_seed": seed,
        "environment": {
            "python_version": platform.python_version(),
            "pytorch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "tokenizers_version": tokenizers.__version__,
            "cuda_available": hw_info["cuda_available"],
            "cuda_version": hw_info["cuda_version"],
            "gpu_name": hw_info["device_name"],
            "platform": platform.platform(),
        },
        "model_configuration": {
            "model_identifier": pretrained_name,
            "tokenizer_identifier": pretrained_name,
            "max_sequence_length": max_length,
            "num_labels": 2,
            "classifier_dropout": model_cfg.get("classifier_dropout", 0.1),
        },
        "training_hyperparameters": {
            "learning_rate": float(train_cfg.get("learning_rate", 2.0e-5)),
            "per_device_train_batch_size": train_batch_size,
            "per_device_eval_batch_size": eval_batch_size,
            "gradient_accumulation_steps": int(train_cfg.get("gradient_accumulation_steps", 4)),
            "effective_batch_size": train_batch_size * int(train_cfg.get("gradient_accumulation_steps", 4)),
            "num_train_epochs": int(train_cfg.get("num_train_epochs", 5)),
            "warmup_ratio": float(train_cfg.get("warmup_ratio", 0.1)),
            "weight_decay": float(train_cfg.get("weight_decay", 0.01)),
            "max_grad_norm": float(train_cfg.get("max_grad_norm", 1.0)),
            "class_weighting": use_class_weighting,
            "class_weights": (
                {"SAFE": round(float(class_weights[0]), 4), "VULNERABLE": round(float(class_weights[1]), 4)}
                if class_weights is not None
                else None
            ),
            "mixed_precision": train_cfg.get("mixed_precision", True) and hw_info["cuda_available"],
        },
        "dataset_integrity": integrity_report,
        "dataset_hashes": {
            "train_parquet": compute_file_sha256(Path("data/train/dataset.parquet")),
            "val_parquet": compute_file_sha256(Path("data/validation/dataset.parquet")),
            "test_parquet": compute_file_sha256(Path("data/test/dataset.parquet")),
            "synthetic_control_parquet": compute_file_sha256(Path("data/test/synthetic_control/control_dataset.parquet")),
        },
        "artifacts": {
            "best_checkpoint": str(best_checkpoint_path),
            "token_length_analysis": str(token_audit_path),
            "validation_metrics": str(results_dir / "validation_metrics.json"),
            "test_results": str(results_dir / "test_results.json"),
            "test_predictions_parquet": str(predictions_dir / "test_predictions.parquet"),
            "test_predictions_json": str(predictions_dir / "test_predictions.json"),
            "synthetic_control_evaluation": str(reports_dir / "synthetic_control_evaluation.json"),
            "error_analysis": str(reports_dir / "error_analysis.json"),
            "error_comparison_phase4_vs_phase5": str(reports_dir / "error_comparison_phase4_vs_phase5.json"),
            "phase_comparison_json": str(reports_dir / "phase_comparison.json"),
            "phase_comparison_csv": str(reports_dir / "phase_comparison.csv"),
            "loss_curve_plot": str(plots_dir / "loss_curve.png"),
            "metric_curve_plot": str(plots_dir / "metric_curve.png"),
        },
        "test_metrics_summary": test_result_standard.metrics.to_dict(),
    }

    with open(output_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    logger.info("Phase 5 completed in %.2f seconds. Manifest saved to %s", elapsed_time, output_dir / "manifest.json")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Phase 5 Transformer Experiment")
    parser.add_argument("--config", type=str, default="configs/phase5_transformer.yaml", help="Path to config yaml")
    parser.add_argument("--force-retrain", action="store_true", help="Force retrain even if checkpoint exists")
    args = parser.parse_args()

    run_phase5(config_path=args.config, force_retrain=args.force_retrain)
