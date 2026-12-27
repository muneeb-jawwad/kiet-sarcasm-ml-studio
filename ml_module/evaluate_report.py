"""Evaluation utilities with explicit Train-vs-Test overfitting detection."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def _get_scores(pipeline: Any, X) -> np.ndarray | None:
    if hasattr(pipeline, "predict_proba"):
        try:
            probs = pipeline.predict_proba(X)
            if probs.shape[1] >= 2:
                return probs[:, 1]
        except Exception:
            pass
    if hasattr(pipeline, "decision_function"):
        try:
            return pipeline.decision_function(X)
        except Exception:
            pass
    return None


def evaluate_model(
    pipeline: Any,
    X_train,
    y_train,
    X_test,
    y_test,
    model_name: str,
    dataset_tag: str,
    train_seconds: float,
    cv_f1: float | None = None,
    overfit_threshold: float = 0.05,
) -> dict[str, Any]:
    """Compute Train, CV, and Test metrics and flag overfitting if gap > threshold."""
    y_train_pred = pipeline.predict(X_train)
    y_test_pred = pipeline.predict(X_test)

    train_acc = float(accuracy_score(y_train, y_train_pred))
    train_f1 = float(f1_score(y_train, y_train_pred, zero_division=0))

    test_acc = float(accuracy_score(y_test, y_test_pred))
    test_prec = float(precision_score(y_test, y_test_pred, zero_division=0))
    test_rec = float(recall_score(y_test, y_test_pred, zero_division=0))
    test_f1 = float(f1_score(y_test, y_test_pred, zero_division=0))

    test_scores = _get_scores(pipeline, X_test)
    roc_auc = float(roc_auc_score(y_test, test_scores)) if test_scores is not None and len(np.unique(y_test)) > 1 else None

    overfit_gap = round(train_f1 - test_f1, 4)
    overfit_status = "OVERFIT_RISK" if overfit_gap > overfit_threshold else "OK"

    tn, fp, fn, tp = confusion_matrix(y_test, y_test_pred, labels=[0, 1]).ravel()

    return {
        "dataset": dataset_tag,
        "model": model_name,
        "train_acc": round(train_acc, 4),
        "train_f1": round(train_f1, 4),
        "cv_f1": round(cv_f1, 4) if cv_f1 is not None else None,
        "test_acc": round(test_acc, 4),
        "test_precision": round(test_prec, 4),
        "test_recall": round(test_rec, 4),
        "test_f1": round(test_f1, 4),
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "overfit_gap": overfit_gap,
        "overfit_status": overfit_status,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "train_sec": round(train_seconds, 2),
    }


def evaluate_by_category(
    pipeline: Any,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    text_col: str | None,
    model_name: str,
    dataset_tag: str,
) -> list[dict[str, Any]]:
    """Break down Test F1 and Accuracy per sarcasm category (Context, Pragmatic, etc.)."""
    if "category" not in test_df.columns or test_df.empty:
        return []

    input_cols = ([text_col] if text_col else []) + feature_cols
    rows = []
    for cat, group in test_df.groupby("category"):
        if len(group) < 5 or group["label"].nunique() < 2:
            continue
        preds = pipeline.predict(group[input_cols])
        rows.append(
            {
                "dataset": dataset_tag,
                "model": model_name,
                "category": cat,
                "samples": int(len(group)),
                "test_acc": round(float(accuracy_score(group["label"], preds)), 4),
                "test_f1": round(float(f1_score(group["label"], preds, zero_division=0)), 4),
            }
        )
    return rows
