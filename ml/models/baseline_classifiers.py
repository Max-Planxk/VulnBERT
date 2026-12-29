"""Baseline classical classifier factory module for VulnBERT.

Provides standard implementations of:
1. Logistic Regression (L2 regularized, balanced class weights).
2. Linear Support Vector Machine (LinearSVC, balanced class weights).
3. Random Forest (Ensemble decision trees, balanced class weights).
4. Majority Class Dummy Classifier (Contextual baseline).
"""

from __future__ import annotations

from typing import Any, Dict

from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC


def create_logistic_regression(
    C: float = 1.0,
    max_iter: int = 2000,
    class_weight: str = "balanced",
    random_state: int = 42,
    solver: str = "lbfgs",
) -> LogisticRegression:
    """Create Logistic Regression classifier with balanced class weighting."""
    return LogisticRegression(
        C=C,
        max_iter=max_iter,
        class_weight=class_weight,
        random_state=random_state,
        solver=solver,
    )


def create_linear_svm(
    C: float = 1.0,
    max_iter: int = 2000,
    class_weight: str = "balanced",
    random_state: int = 42,
) -> LinearSVC:
    """Create Linear Support Vector Classifier with balanced class weighting."""
    return LinearSVC(
        C=C,
        max_iter=max_iter,
        class_weight=class_weight,
        random_state=random_state,
        dual="auto",
    )


def create_random_forest(
    n_estimators: int = 300,
    class_weight: str = "balanced",
    random_state: int = 42,
    n_jobs: int = -1,
    max_depth: Any = None,
) -> RandomForestClassifier:
    """Create Random Forest classifier with balanced class weighting."""
    return RandomForestClassifier(
        n_estimators=n_estimators,
        class_weight=class_weight,
        random_state=random_state,
        n_jobs=n_jobs,
        max_depth=max_depth,
    )


def create_majority_baseline() -> DummyClassifier:
    """Create a dummy classifier that always predicts the most frequent class in train."""
    return DummyClassifier(strategy="most_frequent")


def get_model(model_name: str, config: Dict[str, Any], random_state: int = 42) -> BaseEstimator:
    """Factory helper to instantiate classifiers from model name and config."""
    name_norm = model_name.lower().replace("-", "_")

    if name_norm in ("logistic_regression", "logreg", "lr"):
        cfg = config.get("logistic_regression", {})
        return create_logistic_regression(
            C=cfg.get("C", 1.0),
            max_iter=cfg.get("max_iter", 2000),
            class_weight=cfg.get("class_weight", "balanced"),
            random_state=random_state,
            solver=cfg.get("solver", "lbfgs"),
        )
    elif name_norm in ("linear_svm", "svm", "svc"):
        cfg = config.get("linear_svm", {})
        return create_linear_svm(
            C=cfg.get("C", 1.0),
            max_iter=cfg.get("max_iter", 2000),
            class_weight=cfg.get("class_weight", "balanced"),
            random_state=random_state,
        )
    elif name_norm in ("random_forest", "rf"):
        cfg = config.get("random_forest", {})
        return create_random_forest(
            n_estimators=cfg.get("n_estimators", 300),
            class_weight=cfg.get("class_weight", "balanced"),
            random_state=random_state,
            n_jobs=cfg.get("n_jobs", -1),
            max_depth=cfg.get("max_depth", None),
        )
    elif name_norm in ("majority", "dummy"):
        return create_majority_baseline()
    else:
        raise ValueError(
            f"Unsupported model_name: '{model_name}'. "
            f"Supported: 'logistic_regression', 'linear_svm', 'random_forest', 'majority'."
        )
