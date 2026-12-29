"""TF-IDF feature extraction module for source code vulnerability detection.

Provides word-level and character-level TF-IDF vectorizers tailored for source code:
- Word-level n-grams capture keywords, identifier transitions, and call statements.
- Character-level n-grams capture subword syntax patterns, operators, and substrings.

Strict Leakage Invariant:
- Vectorizers must be fitted ONLY on training code (X_train).
- Validation and test code must ONLY be transformed via transform(), never fit().
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer

# Regex capturing word characters or individual punctuation/operators
CODE_TOKEN_PATTERN = r"(?u)\b\w+\b|[^\w\s]"


def build_word_tfidf(
    ngram_range: Tuple[int, int] = (1, 2),
    min_df: int = 2,
    sublinear_tf: bool = True,
    max_features: int = 5000,
    token_pattern: str = CODE_TOKEN_PATTERN,
) -> TfidfVectorizer:
    """Build word-level TF-IDF vectorizer tailored for source code tokens.

    Args:
        ngram_range: Lower and upper boundary of word n-grams (default 1 to 2).
        min_df: Minimum document frequency threshold to ignore isolated outliers.
        sublinear_tf: If True, apply sublinear scaling (1 + log(tf)) to damp repetitive tokens.
        max_features: Maximum vocabulary size to constrain sparse dimensionality.
        token_pattern: Regex pattern to tokenize code, retaining syntax symbols.

    Returns:
        Unfitted TfidfVectorizer instance.
    """
    return TfidfVectorizer(
        analyzer="word",
        ngram_range=ngram_range,
        min_df=min_df,
        sublinear_tf=sublinear_tf,
        max_features=max_features,
        token_pattern=token_pattern,
        lowercase=False,  # Case-sensitivity matters in source code (e.g., Class vs instance)
    )


def build_char_tfidf(
    ngram_range: Tuple[int, int] = (3, 5),
    min_df: int = 2,
    sublinear_tf: bool = True,
    max_features: int = 10000,
) -> TfidfVectorizer:
    """Build character-level TF-IDF vectorizer to capture subword syntactic fragments.

    Args:
        ngram_range: Lower and upper boundary of character n-grams (default 3 to 5).
        min_df: Minimum document frequency threshold.
        sublinear_tf: If True, apply sublinear scaling.
        max_features: Maximum vocabulary size.

    Returns:
        Unfitted TfidfVectorizer instance.
    """
    return TfidfVectorizer(
        analyzer="char",
        ngram_range=ngram_range,
        min_df=min_df,
        sublinear_tf=sublinear_tf,
        max_features=max_features,
        lowercase=False,
    )


def get_vectorizer(feature_type: str, config: Dict[str, Any]) -> TfidfVectorizer:
    """Factory helper to instantiate vectorizers from configuration dictionary."""
    if feature_type == "word":
        cfg = config.get("word", {})
        return build_word_tfidf(
            ngram_range=tuple(cfg.get("ngram_range", [1, 2])),
            min_df=cfg.get("min_df", 2),
            sublinear_tf=cfg.get("sublinear_tf", True),
            max_features=cfg.get("max_features", 5000),
            token_pattern=cfg.get("token_pattern", CODE_TOKEN_PATTERN),
        )
    elif feature_type == "char":
        cfg = config.get("char", {})
        return build_char_tfidf(
            ngram_range=tuple(cfg.get("ngram_range", [3, 5])),
            min_df=cfg.get("min_df", 2),
            sublinear_tf=cfg.get("sublinear_tf", True),
            max_features=cfg.get("max_features", 10000),
        )
    else:
        raise ValueError(f"Unknown feature_type: {feature_type}. Must be 'word' or 'char'.")
