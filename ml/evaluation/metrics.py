"""Evaluation metrics calculation module for VulnBERT.

Calculates general classification metrics (Accuracy, Precision, Recall, F1)
alongside domain-critical cybersecurity metrics:
- Vulnerability Recall: Proportion of actual vulnerabilities detected (Sensitivity).
- Vulnerability Precision: Proportion of flagged vulnerabilities that are truly vulnerable.
- False Negative Rate (FNR): Missed vulnerabilities / all true vulnerabilities.
- False Positive Rate (FPR): False alarms / all true safe samples.
- Confusion Matrix: True Negatives (TN), False Positives (FP), False Negatives (FN), True Positives (TP).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Sequence, Union

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


@dataclass
class EvaluationMetrics:
    """Encapsulates all evaluation metrics for a single model run."""

    accuracy: float
    precision: float
    recall: float
    f1: float
    macro_f1: float
    weighted_f1: float
    vulnerability_precision: float
    vulnerability_recall: float
    vulnerability_f1: float
    false_positive_rate: float
    false_negative_rate: float
    true_negatives: int
    false_positives: int
    false_negatives: int
    true_positives: int
    total_samples: int

    def to_dict(self) -> Dict[str, Any]:
        """Convert metrics to dictionary."""
        return asdict(self)


def calculate_metrics(
    y_true: Union[Sequence[int], np.ndarray],
    y_pred: Union[Sequence[int], np.ndarray],
) -> EvaluationMetrics:
    """Calculate comprehensive classification and cybersecurity metrics.

    Assumes binary encoding:
        0 = SAFE (Negative class)
        1 = VULNERABLE (Positive class)
    """
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_pred, dtype=int)

    if len(y_t) != len(y_p):
        raise ValueError(f"Length mismatch: y_true has {len(y_t)} items, y_pred has {len(y_p)}.")

    acc = float(accuracy_score(y_t, y_p))

    # Binary metrics (pos_label=1 is VULNERABLE)
    prec = float(precision_score(y_t, y_p, pos_label=1, zero_division=0))
    rec = float(recall_score(y_t, y_p, pos_label=1, zero_division=0))
    f1 = float(f1_score(y_t, y_p, pos_label=1, zero_division=0))

    macro_f1 = float(f1_score(y_t, y_p, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_t, y_p, average="weighted", zero_division=0))

    # Confusion Matrix: [[TN, FP], [FN, TP]]
    # labels=[0, 1] ensures matrix shape is always 2x2 even if one class is unpredicted
    cm = confusion_matrix(y_t, y_p, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

    # Cybersecurity error rates
    total_vuln = fn + tp
    fnr = float(fn / total_vuln) if total_vuln > 0 else 0.0

    total_safe = tn + fp
    fpr = float(fp / total_safe) if total_safe > 0 else 0.0

    return EvaluationMetrics(
        accuracy=round(acc, 4),
        precision=round(prec, 4),
        recall=round(rec, 4),
        f1=round(f1, 4),
        macro_f1=round(macro_f1, 4),
        weighted_f1=round(weighted_f1, 4),
        vulnerability_precision=round(prec, 4),
        vulnerability_recall=round(rec, 4),
        vulnerability_f1=round(f1, 4),
        false_positive_rate=round(fpr, 4),
        false_negative_rate=round(fnr, 4),
        true_negatives=tn,
        false_positives=fp,
        false_negatives=fn,
        true_positives=tp,
        total_samples=len(y_t),
    )
