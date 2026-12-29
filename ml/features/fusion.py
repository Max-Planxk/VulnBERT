"""Feature scaling, ablation, and sparse/dense fusion module for Phase 4.

Provides scikit-learn compatible transformer `StructuralFeatureFusion` that couples:
1. Lexical TF-IDF Vectorization (Word or Char)
2. Deterministic AST / Complexity / Security API extraction
3. Leakage-safe dense standardization (`StandardScaler` fitted strictly on train)
4. Sparse horizontal stacking (`scipy.sparse.hstack`)

Supported Ablation Modes:
- 'tfidf_only': Pure lexical representation (Phase 3 baseline reproduction)
- 'ast_only': AST node distribution counts only (46 features)
- 'security_only': Security API patterns only (42 features)
- 'structural_only': AST nodes + code complexity metrics (58 features)
- 'tfidf_structural': Lexical TF-IDF + AST nodes + complexity metrics
- 'full_fusion': Lexical TF-IDF + AST nodes + complexity + security API features
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Sequence, Union

import numpy as np
from scipy.sparse import csr_matrix, hstack, issparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

from ml.features.ast_features import PythonASTFeatureExtractor
from ml.features.tfidf import get_vectorizer

FusionMode = Literal[
    "tfidf_only",
    "ast_only",
    "security_only",
    "structural_only",
    "tfidf_structural",
    "full_fusion",
]


class StructuralFeatureFusion(BaseEstimator, TransformerMixin):
    """Coupled feature extraction, scaling, and fusion pipeline for source code."""

    def __init__(
        self,
        mode: FusionMode = "full_fusion",
        tfidf_type: str = "word",
        tfidf_config: Optional[Dict[str, Any]] = None,
        with_mean: bool = False,  # False allows sparse compatibility if needed
    ) -> None:
        self.mode = mode
        self.tfidf_type = tfidf_type
        self.tfidf_config = tfidf_config or {}
        self.with_mean = with_mean

        # 1. Initialize TF-IDF Vectorizer
        self.vectorizer: Optional[TfidfVectorizer] = None
        if self.mode in ("tfidf_only", "tfidf_structural", "full_fusion"):
            self.vectorizer = get_vectorizer(self.tfidf_type, self.tfidf_config)

        # 2. Initialize AST Extractor with appropriate ablation flags
        include_ast = self.mode in ("ast_only", "structural_only", "tfidf_structural", "full_fusion")
        include_comp = self.mode in ("structural_only", "tfidf_structural", "full_fusion")
        include_sec = self.mode in ("security_only", "full_fusion")

        self.ast_extractor: Optional[PythonASTFeatureExtractor] = None
        if self.mode != "tfidf_only":
            self.ast_extractor = PythonASTFeatureExtractor(
                include_ast_nodes=include_ast,
                include_complexity=include_comp,
                include_security_apis=include_sec,
            )

        # 3. Dense Scaler
        self.scaler: Optional[StandardScaler] = None
        if self.ast_extractor is not None:
            self.scaler = StandardScaler(with_mean=self.with_mean)

        self._fitted_feature_names: List[str] = []

    def fit(self, X: Sequence[str], y: Optional[Any] = None) -> StructuralFeatureFusion:
        """Fit feature extractors and scalers strictly on training source code."""
        code_list = list(X)
        feature_names: List[str] = []

        # Fit TF-IDF on training code if active
        if self.vectorizer is not None:
            self.vectorizer.fit(code_list)
            tfidf_names = [f"tfidf_{name}" for name in self.vectorizer.get_feature_names_out()]
            feature_names.extend(tfidf_names)

        # Extract and fit scaler on dense structural features if active
        if self.ast_extractor is not None and self.scaler is not None:
            dense_matrix = self.ast_extractor.transform(code_list)
            self.scaler.fit(dense_matrix)
            struct_names = [f"struct_{name}" for name in self.ast_extractor.get_feature_names()]
            feature_names.extend(struct_names)

        self._fitted_feature_names = feature_names
        return self

    def transform(self, X: Sequence[str]) -> csr_matrix:
        """Transform source code into sparse feature matrix using fitted parameters."""
        code_list = list(X)

        if self.mode == "tfidf_only":
            if self.vectorizer is None:
                raise RuntimeError("Vectorizer is not initialized for tfidf_only mode.")
            return self.vectorizer.transform(code_list)

        elif self.mode in ("ast_only", "security_only", "structural_only"):
            if self.ast_extractor is None or self.scaler is None:
                raise RuntimeError("AST extractor / scaler not initialized.")
            dense = self.ast_extractor.transform(code_list)
            dense_scaled = self.scaler.transform(dense)
            return csr_matrix(dense_scaled)

        else:
            # Combined fusion modes: tfidf_structural and full_fusion
            if self.vectorizer is None or self.ast_extractor is None or self.scaler is None:
                raise RuntimeError("Components not fully initialized for combined fusion.")
            tfidf_sparse = self.vectorizer.transform(code_list)
            dense = self.ast_extractor.transform(code_list)
            dense_scaled = self.scaler.transform(dense)
            dense_sparse = csr_matrix(dense_scaled)
            fused = hstack([tfidf_sparse, dense_sparse], format="csr")
            return fused

    def get_feature_names_out(self, input_features: Optional[Any] = None) -> np.ndarray:
        """Return array of output feature names corresponding to feature columns."""
        return np.array(self._fitted_feature_names)
