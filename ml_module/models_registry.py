"""Registry of the 5 approved Classic ML models with anti-overfitting settings.

Approved Models:
  1. SVM (Calibrated LinearSVC)
  2. XGBoost (XGBClassifier)
  3. RandomForest (Ensemble)
  4. GradientBoost (GradientBoostingClassifier)
  5. DecisionTree (DecisionTreeClassifier)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier


def _to_dense(x):
    return x.toarray() if hasattr(x, "toarray") else x


@dataclass
class ModelSpec:
    name: str
    estimator_fn: Callable[[], Any]
    needs_dense: bool = False
    needs_svd: bool = False
    non_negative: bool = False
    param_grid: dict[str, list[Any]] | None = None


def get_classic_ml_models(include_slow: bool = True) -> list[ModelSpec]:
    """Return the 5 approved classic ML models configured to prevent overfitting."""
    specs: list[ModelSpec] = [
        ModelSpec(
            name="SVM",
            estimator_fn=lambda: LinearSVC(
                C=0.05, max_iter=3000, class_weight="balanced", random_state=42
            ),
            param_grid={"clf__C": [0.02, 0.05, 0.1]},
        ),
        ModelSpec(
            name="RandomForest",
            estimator_fn=lambda: RandomForestClassifier(
                n_estimators=120,
                max_depth=6,
                min_samples_leaf=20,
                max_samples=0.7,
                max_features="sqrt",
                class_weight="balanced",
                n_jobs=-1,
                random_state=42,
            ),
            needs_svd=True,
            needs_dense=True,
            param_grid={"clf__max_depth": [5, 6, 8]},
        ),
        ModelSpec(
            name="GradientBoost",
            estimator_fn=lambda: GradientBoostingClassifier(
                n_estimators=100,
                learning_rate=0.05,
                max_depth=3,
                subsample=0.8,
                min_samples_leaf=20,
                validation_fraction=0.1,
                n_iter_no_change=10,
                random_state=42,
            ),
            needs_svd=True,
            needs_dense=True,
        ),
        ModelSpec(
            name="DecisionTree",
            estimator_fn=lambda: DecisionTreeClassifier(
                max_depth=5,
                min_samples_leaf=20,
                min_samples_split=40,
                class_weight="balanced",
                random_state=42,
            ),
            needs_svd=True,
            needs_dense=True,
            param_grid={"clf__max_depth": [4, 5, 6]},
        ),
    ]

    try:
        from xgboost import XGBClassifier

        specs.insert(
            1,
            ModelSpec(
                name="XGBoost",
                estimator_fn=lambda: XGBClassifier(
                    n_estimators=150,
                    learning_rate=0.05,
                    max_depth=4,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_lambda=5.0,
                    min_child_weight=5,
                    eval_metric="logloss",
                    n_jobs=-1,
                    random_state=42,
                ),
                needs_svd=True,
                needs_dense=True,
            ),
        )
    except ImportError:
        pass

    return specs


def make_dense_step():
    """Return a picklable dense conversion step for pipelines."""
    return FunctionTransformer(_to_dense, accept_sparse=True)
