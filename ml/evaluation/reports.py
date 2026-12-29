"""Evaluation reporting, visualization, and feature analysis for VulnBERT."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless/CI execution
import matplotlib.pyplot as plt
import numpy as np


def plot_confusion_matrix(
    cm: np.ndarray,
    labels: List[str] = ("SAFE", "VULNERABLE"),
    title: str = "Confusion Matrix",
    output_path: Optional[str] = None,
) -> None:
    """Plot and save a clean, high-contrast confusion matrix visualization."""
    fig, ax = plt.subplots(figsize=(5, 4), dpi=150)
    cax = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.set_title(title, fontsize=12, pad=12)
    fig.colorbar(cax)

    tick_marks = np.arange(len(labels))
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(labels, fontsize=10)

    # Print numerical annotations inside each cell
    thresh = cm.max() / 2.0 if cm.max() > 0 else 1.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            color = "white" if val > thresh else "black"
            ax.text(j, i, str(val), horizontalalignment="center", color=color, fontsize=12, fontweight="bold")

    ax.set_ylabel("True Ground Truth", fontsize=10)
    ax.set_xlabel("Predicted Label", fontsize=10)
    plt.tight_layout()

    if output_path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out)
    plt.close(fig)


def extract_top_features(
    vectorizer: Any,
    classifier: Any,
    top_k: int = 20,
) -> Dict[str, List[Tuple[str, float]]]:
    """Extract most influential positive and negative features from linear classifiers.

    Positive coefficients -> Correlated with VULNERABLE class.
    Negative coefficients -> Correlated with SAFE class.
    """
    if not hasattr(classifier, "coef_"):
        return {"top_vulnerable_features": [], "top_safe_features": []}

    feature_names = vectorizer.get_feature_names_out()
    coef = classifier.coef_[0]

    top_pos_idx = np.argsort(coef)[-top_k:][::-1]
    top_neg_idx = np.argsort(coef)[:top_k]

    top_vuln = [(str(feature_names[i]), float(round(coef[i], 4))) for i in top_pos_idx]
    top_safe = [(str(feature_names[i]), float(round(coef[i], 4))) for i in top_neg_idx]

    return {
        "top_vulnerable_features": top_vuln,
        "top_safe_features": top_safe,
    }
