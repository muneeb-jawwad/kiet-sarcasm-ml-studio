"""Registry of Classic Machine Learning models with built-in anti-overfitting settings.

Zero Deep Learning / Neural Networks. Includes linear, margin-based, Naive Bayes,
tree/forest, boosting, distance-based, and meta-ensemble models.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.linear_model import (
    LogisticRegression,
    RidgeClassifier,
    SGDClassifier,
)
from sklearn.naive_bayes import BernoulliNB, ComplementNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import LinearSVC, SVC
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
    """Return classic ML models configured with regularization to prevent overfitting."""
    specs: list[ModelSpec] = [
        # --- Linear & Margin-Based (Sparse TF-IDF native, fast, strong regularization) ---
        ModelSpec(
            name="LogisticRegression",
            estimator_fn=lambda: LogisticRegression(
                C=0.1, max_iter=1000, class_weight="balanced", random_state=42
            ),
            param_grid={"clf__C": [0.05, 0.1, 0.25]},
        ),
        ModelSpec(
            name="LinearSVC",
            estimator_fn=lambda: LinearSVC(
                C=0.05, max_iter=3000, class_weight="balanced", random_state=42
            ),
            param_grid={"clf__C": [0.01, 0.05, 0.1]},
        ),
        ModelSpec(
            name="SGDClassifier",
            estimator_fn=lambda: SGDClassifier(
                loss="log_loss",
                alpha=1e-3,
                penalty="l2",
                max_iter=1000,
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=5,
                class_weight="balanced",
                random_state=42,
            ),
            param_grid={"clf__alpha": [5e-4, 1e-3, 5e-3]},
        ),
        ModelSpec(
            name="RidgeClassifier",
            estimator_fn=lambda: RidgeClassifier(
                alpha=10.0, class_weight="balanced", random_state=42
            ),
            param_grid={"clf__alpha": [5.0, 10.0, 20.0]},
        ),
        ModelSpec(
            name="PassiveAggressive",
            estimator_fn=lambda: SGDClassifier(
                loss="hinge",
                penalty=None,
                learning_rate="pa1",
                eta0=0.01,
                max_iter=1000,
                early_stopping=True,
                validation_fraction=0.1,
                class_weight="balanced",
                random_state=42,
            ),
            param_grid={"clf__eta0": [0.005, 0.01, 0.05]},
        ),
        # --- Naive Bayes (Non-negative features, smoothing alpha prevents overfitting) ---
        ModelSpec(
            name="MultinomialNB",
            estimator_fn=lambda: MultinomialNB(alpha=2.0),
            non_negative=True,
            param_grid={"clf__alpha": [1.0, 2.0, 5.0]},
        ),
        ModelSpec(
            name="ComplementNB",
            estimator_fn=lambda: ComplementNB(alpha=2.0),
            non_negative=True,
            param_grid={"clf__alpha": [1.0, 2.0, 5.0]},
        ),
        ModelSpec(
            name="BernoulliNB",
            estimator_fn=lambda: BernoulliNB(alpha=2.0),
            non_negative=True,
            param_grid={"clf__alpha": [1.0, 2.0, 5.0]},
        ),
        # --- Tree & Bagging (SVD-reduced + strict depth/leaf limits to prevent memorization) ---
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
        ModelSpec(
            name="RandomForest",
            estimator_fn=lambda: RandomForestClassifier(
                n_estimators=100,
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
            name="ExtraTrees",
            estimator_fn=lambda: ExtraTreesClassifier(
                n_estimators=100,
                max_depth=6,
                min_samples_leaf=20,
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
            name="BaggingClassifier",
            estimator_fn=lambda: BaggingClassifier(
                estimator=DecisionTreeClassifier(max_depth=5, min_samples_leaf=20, random_state=42),
                n_estimators=25,
                max_samples=0.7,
                max_features=0.7,
                n_jobs=-1,
                random_state=42,
            ),
            needs_svd=True,
            needs_dense=True,
        ),
        # --- Boosting (Early stopping / shallow depth / shrinkage) ---
        ModelSpec(
            name="AdaBoost",
            estimator_fn=lambda: AdaBoostClassifier(
                estimator=DecisionTreeClassifier(max_depth=1, min_samples_leaf=20, random_state=42),
                n_estimators=60,
                learning_rate=0.3,
                random_state=42,
            ),
            needs_svd=True,
            needs_dense=True,
        ),
        ModelSpec(
            name="HistGradientBoosting",
            estimator_fn=lambda: HistGradientBoostingClassifier(
                max_iter=120,
                learning_rate=0.03,
                max_depth=4,
                min_samples_leaf=30,
                l2_regularization=5.0,
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=10,
                random_state=42,
            ),
            needs_svd=True,
            needs_dense=True,
        ),
        # --- Distance-based (k >= 15, uniform weights to avoid train memorization) ---
        ModelSpec(
            name="KNeighbors",
            estimator_fn=lambda: KNeighborsClassifier(n_neighbors=15, weights="uniform", n_jobs=-1),
            needs_svd=True,
            needs_dense=True,
            param_grid={"clf__n_neighbors": [11, 15, 21]},
        ),
    ]

    if include_slow:
        specs.extend(
            [
                ModelSpec(
                    name="SVC_RBF",
                    estimator_fn=lambda: SVC(
                        C=1.0, kernel="rbf", class_weight="balanced", probability=True, random_state=42
                    ),
                    needs_svd=True,
                    needs_dense=True,
                ),
                ModelSpec(
                    name="GradientBoosting",
                    estimator_fn=lambda: GradientBoostingClassifier(
                        n_estimators=100,
                        learning_rate=0.05,
                        max_depth=3,
                        subsample=0.8,
                        min_samples_leaf=10,
                        validation_fraction=0.1,
                        n_iter_no_change=10,
                        random_state=42,
                    ),
                    needs_svd=True,
                    needs_dense=True,
                ),
            ]
        )

    # Optional boosting libraries if installed in the target environment
    try:
        from xgboost import XGBClassifier

        specs.append(
            ModelSpec(
                name="XGBoost",
                estimator_fn=lambda: XGBClassifier(
                    n_estimators=200,
                    learning_rate=0.05,
                    max_depth=5,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_lambda=2.0,
                    eval_metric="logloss",
                    n_jobs=-1,
                    random_state=42,
                ),
                needs_svd=True,
                needs_dense=True,
            )
        )
    except ImportError:
        pass

    try:
        from lightgbm import LGBMClassifier

        specs.append(
            ModelSpec(
                name="LightGBM",
                estimator_fn=lambda: LGBMClassifier(
                    n_estimators=200,
                    learning_rate=0.05,
                    max_depth=6,
                    num_leaves=31,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_lambda=2.0,
                    class_weight="balanced",
                    n_jobs=-1,
                    random_state=42,
                    verbose=-1,
                ),
                needs_svd=True,
                needs_dense=True,
            )
        )
    except ImportError:
        pass

    try:
        from catboost import CatBoostClassifier

        specs.append(
            ModelSpec(
                name="CatBoost",
                estimator_fn=lambda: CatBoostClassifier(
                    iterations=250,
                    learning_rate=0.05,
                    depth=6,
                    l2_leaf_reg=5.0,
                    verbose=0,
                    random_seed=42,
                ),
                needs_svd=True,
                needs_dense=True,
            )
        )
    except ImportError:
        pass

    # --- Meta-Ensembles combining diverse regularized linear + NB models ---
    specs.append(
        ModelSpec(
            name="VotingEnsemble",
            estimator_fn=lambda: VotingClassifier(
                estimators=[
                    ("lr", LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced", random_state=42)),
                    ("nb", ComplementNB(alpha=2.0)),
                    ("sgd", SGDClassifier(loss="log_loss", alpha=1e-3, early_stopping=True, class_weight="balanced", random_state=42)),
                ],
                voting="soft",
                n_jobs=-1,
            ),
            non_negative=True,
        )
    )
    specs.append(
        ModelSpec(
            name="StackingEnsemble",
            estimator_fn=lambda: StackingClassifier(
                estimators=[
                    ("lr", LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced", random_state=42)),
                    ("svc", LinearSVC(C=0.05, max_iter=3000, class_weight="balanced", random_state=42)),
                    ("nb", ComplementNB(alpha=2.0)),
                ],
                final_estimator=LogisticRegression(C=0.1, max_iter=1000, random_state=42),
                cv=3,
                n_jobs=-1,
            ),
            non_negative=True,
        )
    )

    return specs


def make_dense_step():
    """Return a picklable dense conversion step for pipelines."""
    return FunctionTransformer(_to_dense, accept_sparse=True)
