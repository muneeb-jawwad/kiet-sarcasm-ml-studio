"""Leak-free, anti-overfitting feature pipeline supporting Case A, Case B, and Case B2.

All transformers are composed inside scikit-learn Pipelines / ColumnTransformers
so `.fit()` only ever sees training folds.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import MaxAbsScaler, OneHotEncoder, StandardScaler


def build_text_vectorizer(
    word_max_features: int = 4000,
    char_max_features: int = 4000,
    min_df: int = 5,
    max_df: float = 0.85,
) -> FeatureUnion:
    """Word + Character-WB TF-IDF with frequency caps to prevent memorizing rare tokens."""
    word_tfidf = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=min_df,
        max_df=max_df,
        max_features=word_max_features,
        sublinear_tf=True,
        strip_accents="unicode",
    )
    char_tfidf = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=max(min_df, 5),
        max_df=max_df,
        max_features=char_max_features,
        sublinear_tf=True,
    )
    return FeatureUnion(
        transformer_list=[
            ("word_tfidf", word_tfidf),
            ("char_tfidf", char_tfidf),
        ]
    )


def build_feature_preprocessor(
    text_col: Optional[str] = "text",
    numeric_cols: Optional[Sequence[str]] = None,
    categorical_cols: Optional[Sequence[str]] = None,
    min_df: int = 3,
    reduce_dim: Optional[int] = None,
    non_negative: bool = False,
) -> Pipeline:
    """Build a unified ColumnTransformer for text-only, features-only, or hybrid inputs.

    Args:
        text_col: Name of text column, or None for Case B2 (features-only).
        numeric_cols: Optional numeric feature columns from other modules (Case B).
        categorical_cols: Optional low-cardinality categorical columns (Case B).
        min_df: Minimum document frequency for TF-IDF (anti-overfitting).
        reduce_dim: If set (e.g. 150), applies TruncatedSVD after TF-IDF for tree/KNN models.
        non_negative: If True (e.g. MultinomialNB/ComplementNB), keeps features >= 0.
    """
    transformers = []

    if text_col:
        text_vec = build_text_vectorizer(min_df=min_df)
        if reduce_dim is not None and not non_negative:
            text_pipe = Pipeline(
                [
                    ("tfidf", text_vec),
                    ("svd", TruncatedSVD(n_components=reduce_dim, n_iter=2, random_state=42)),
                ]
            )
        else:
            text_pipe = text_vec
        transformers.append(("text", text_pipe, text_col))

    num_cols = list(numeric_cols or [])
    if num_cols:
        scaler = MaxAbsScaler() if non_negative else StandardScaler(with_mean=False)
        num_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", scaler),
            ]
        )
        transformers.append(("num", num_pipe, num_cols))

    cat_cols = list(categorical_cols or [])
    if cat_cols:
        cat_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
                ("ohe", OneHotEncoder(handle_unknown="ignore", max_categories=25)),
            ]
        )
        transformers.append(("cat", cat_pipe, cat_cols))

    if not transformers:
        raise ValueError("At least one of text_col, numeric_cols, or categorical_cols must be provided.")

    return Pipeline([("preprocessor", ColumnTransformer(transformers=transformers, remainder="drop"))])


def split_feature_types(df: pd.DataFrame, feature_cols: Sequence[str]) -> tuple[list[str], list[str]]:
    """Separate extra feature columns into numeric and categorical lists."""
    numeric_cols = []
    categorical_cols = []
    for col in feature_cols:
        if col not in df.columns:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            numeric_cols.append(col)
        else:
            categorical_cols.append(col)
    return numeric_cols, categorical_cols
