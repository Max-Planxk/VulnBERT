"""Evaluation module for Phase 5 Transformer models.

Calculates:
1. Cybersecurity and standard classification metrics.
2. Threshold-dependent performance curves and threshold selection on validation split.
3. Detailed error categorization and comparison against Phase 4 models.
4. Synthetic control evaluations.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ml.evaluation.metrics import EvaluationMetrics, calculate_metrics
from ml.models.transformer_classifier import CodeTransformerClassifier


@dataclass
class ModelEvaluationResult:
    """Encapsulates full evaluation outputs for a dataset partition."""

    split_name: str
    loss: float
    metrics: EvaluationMetrics
    threshold: float
    sample_ids: List[str]
    y_true: List[int]
    y_pred: List[int]
    probabilities: List[float]  # Probabilities of class 1 (VULNERABLE)

    def to_dict(self) -> Dict[str, Any]:
        """Convert result to dictionary."""
        d = asdict(self)
        d["metrics"] = self.metrics.to_dict()
        return d


class TransformerEvaluator:
    """Evaluates transformer classifiers across splits, thresholds, and baselines."""

    @staticmethod
    def evaluate(
        model: CodeTransformerClassifier,
        data_loader: DataLoader,
        device: torch.device,
        split_name: str = "validation",
        threshold: float = 0.5,
    ) -> ModelEvaluationResult:
        """Run inference over a DataLoader and compute metrics at specified threshold."""
        model.eval()
        total_loss = 0.0
        num_batches = 0

        all_sample_ids: List[str] = []
        all_true: List[int] = []
        all_probs: List[float] = []

        with torch.no_grad():
            for batch in data_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)
                sample_ids = batch["sample_ids"]

                loss, logits, probs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )

                if loss is not None:
                    total_loss += loss.item()
                    num_batches += 1

                vuln_probs = probs[:, 1].detach().cpu().numpy().tolist()
                true_labels = labels.detach().cpu().numpy().tolist()

                all_sample_ids.extend(sample_ids)
                all_true.extend(true_labels)
                all_probs.extend(vuln_probs)

        avg_loss = float(total_loss / max(num_batches, 1))
        preds = [1 if p >= threshold else 0 for p in all_probs]

        metrics = calculate_metrics(all_true, preds)

        return ModelEvaluationResult(
            split_name=split_name,
            loss=round(avg_loss, 4),
            metrics=metrics,
            threshold=threshold,
            sample_ids=all_sample_ids,
            y_true=all_true,
            y_pred=preds,
            probabilities=[round(p, 4) for p in all_probs],
        )

    @staticmethod
    def tune_threshold(
        model: CodeTransformerClassifier,
        val_loader: DataLoader,
        device: torch.device,
        metric_name: str = "macro_f1",
        threshold_range: Sequence[float] = tuple(np.round(np.arange(0.1, 0.95, 0.05), 2)),
    ) -> Tuple[float, ModelEvaluationResult, Dict[float, Dict[str, float]]]:
        """Tune decision threshold strictly on the validation partition.

        Returns:
            (best_threshold, best_val_result, threshold_metrics_map)
        """
        # Run inference once to collect raw probabilities
        baseline_result = TransformerEvaluator.evaluate(
            model=model,
            data_loader=val_loader,
            device=device,
            split_name="validation",
            threshold=0.5,
        )

        all_true = baseline_result.y_true
        all_probs = baseline_result.probabilities

        threshold_map: Dict[float, Dict[str, float]] = {}
        best_threshold = 0.5
        best_score = -1.0
        best_metrics: Optional[EvaluationMetrics] = None

        for t in threshold_range:
            preds = [1 if p >= t else 0 for p in all_probs]
            m = calculate_metrics(all_true, preds)
            score = getattr(m, metric_name, m.macro_f1)

            threshold_map[float(t)] = {
                "accuracy": m.accuracy,
                "precision": m.precision,
                "recall": m.recall,
                "f1": m.f1,
                "macro_f1": m.macro_f1,
                "vulnerability_recall": m.vulnerability_recall,
                "false_positive_rate": m.false_positive_rate,
                "false_negative_rate": m.false_negative_rate,
            }

            if score > best_score:
                best_score = score
                best_threshold = float(t)
                best_metrics = m

        tuned_result = ModelEvaluationResult(
            split_name="validation_tuned",
            loss=baseline_result.loss,
            metrics=best_metrics if best_metrics is not None else baseline_result.metrics,
            threshold=best_threshold,
            sample_ids=baseline_result.sample_ids,
            y_true=baseline_result.y_true,
            y_pred=[1 if p >= best_threshold else 0 for p in all_probs],
            probabilities=baseline_result.probabilities,
        )

        return best_threshold, tuned_result, threshold_map

    @staticmethod
    def extract_error_analysis(
        eval_result: ModelEvaluationResult,
        metadata_df: pd.DataFrame,
        code_list: Sequence[str],
    ) -> List[Dict[str, Any]]:
        """Extract detailed error records for false positives and false negatives."""
        meta_dict = metadata_df.set_index("sample_id").to_dict(orient="index")
        errors: List[Dict[str, Any]] = []

        for sid, y_t, y_p, prob in zip(
            eval_result.sample_ids,
            eval_result.y_true,
            eval_result.y_pred,
            eval_result.probabilities,
        ):
            if y_t != y_p:
                error_type = "FALSE_POSITIVE" if (y_t == 0 and y_p == 1) else "FALSE_NEGATIVE"
                meta = meta_dict.get(sid, {})
                cwe_id = meta.get("cwe_id")
                repo = meta.get("repository_id")
                commit = meta.get("commit_hash")
                cat = meta.get("vulnerability_category")

                # Find code corresponding to this sample
                idx = eval_result.sample_ids.index(sid)
                code_snippet = code_list[idx] if idx < len(code_list) else ""

                errors.append(
                    {
                        "sample_id": sid,
                        "error_type": error_type,
                        "true_label": "SAFE" if y_t == 0 else "VULNERABLE",
                        "predicted_label": "SAFE" if y_p == 0 else "VULNERABLE",
                        "confidence_score": prob,
                        "repository_id": repo,
                        "cwe_id": cwe_id if pd.notna(cwe_id) else None,
                        "category": cat if pd.notna(cat) else None,
                        "commit_hash": commit if pd.notna(commit) else None,
                        "code": code_snippet,
                    }
                )

        return errors

    @staticmethod
    def compare_phase4_vs_phase5_errors(
        phase4_error_file: Union[str, Path],
        phase5_errors: Sequence[Dict[str, Any]],
        phase4_run_id: str = "exp_f_full_fusion_word_random_forest",
    ) -> Dict[str, Any]:
        """Cross-phase error comparison between Phase 4 Random Forest and Phase 5 CodeBERT."""
        p4_path = Path(phase4_error_file)
        if not p4_path.exists():
            return {"error": f"Phase 4 error file not found at {p4_path}"}

        with open(p4_path, "r", encoding="utf-8") as f:
            p4_all_errors = json.load(f)

        p4_errors_list = p4_all_errors.get(phase4_run_id, [])
        p4_error_map = {e["sample_id"]: e for e in p4_errors_list}
        p5_error_map = {e["sample_id"]: e for e in phase5_errors}

        p4_sids = set(p4_error_map.keys())
        p5_sids = set(p5_error_map.keys())

        # 1. Phase 4 FN that CodeBERT correctly detects
        p4_fn = {sid for sid, e in p4_error_map.items() if e["error_type"] == "FALSE_NEGATIVE"}
        fixed_fn = [p4_error_map[sid] for sid in (p4_fn - p5_sids)]

        # 2. Phase 4 FP that CodeBERT eliminates
        p4_fp = {sid for sid, e in p4_error_map.items() if e["error_type"] == "FALSE_POSITIVE"}
        eliminated_fp = [p4_error_map[sid] for sid in (p4_fp - p5_sids)]

        # 3. Errors difficult for both
        persistent_errors = [
            {
                "sample_id": sid,
                "phase4_error": p4_error_map[sid]["error_type"],
                "phase5_error": p5_error_map[sid]["error_type"],
                "true_label": p5_error_map[sid]["true_label"],
                "repository_id": p5_error_map[sid]["repository_id"],
                "cwe_id": p5_error_map[sid]["cwe_id"],
                "code": p5_error_map[sid]["code"],
            }
            for sid in (p4_sids & p5_sids)
        ]

        # 4. New errors introduced by CodeBERT
        new_errors = [p5_error_map[sid] for sid in (p5_sids - p4_sids)]

        return {
            "phase4_reference_model": phase4_run_id,
            "phase4_total_errors": len(p4_errors_list),
            "phase5_total_errors": len(phase5_errors),
            "summary": {
                "phase4_false_negatives_fixed_by_codebert": len(fixed_fn),
                "phase4_false_positives_eliminated_by_codebert": len(eliminated_fp),
                "persistent_shared_errors": len(persistent_errors),
                "newly_introduced_transformer_errors": len(new_errors),
            },
            "phase4_false_negatives_fixed_by_codebert": fixed_fn,
            "phase4_false_positives_eliminated_by_codebert": eliminated_fp,
            "persistent_shared_errors": persistent_errors,
            "newly_introduced_transformer_errors": new_errors,
        }
