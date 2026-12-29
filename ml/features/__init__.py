"""Feature engineering package for VulnBERT."""

from ml.features.ast_features import PythonASTFeatureExtractor
from ml.features.fusion import FusionMode, StructuralFeatureFusion
from ml.features.tfidf import (
    build_char_tfidf,
    build_word_tfidf,
    get_vectorizer,
)

__all__ = [
    "build_char_tfidf",
    "build_word_tfidf",
    "get_vectorizer",
    "PythonASTFeatureExtractor",
    "StructuralFeatureFusion",
    "FusionMode",
]
