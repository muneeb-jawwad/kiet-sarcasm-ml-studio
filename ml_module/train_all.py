"""Train and compare all classic ML models with anti-overfitting validation.

Supports:
  1. Workspace mode (default): trains on `english`, `roman_urdu`, and `combined`.
  2. External team mode (`--external-csv`): auto-handles Case A (text), Case B (text + features),
     and Case B2 (features-only).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Optional

import joblib
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from ml_module.data_adapter import (
    load_external_dataset,
    load_workspace_datasets,
    make_leak_free_split,
)
from ml_module.evaluate_report import evaluate_by_category, evaluate_model
from ml_module.feature_pipeline import build_feature_preprocessor, split_feature_types
from ml_module.models_registry import get_classic_ml_models, make_dense_step

MODULE_DIR = Path(__file__).resolve().parent
SAVED_MODELS_DIR = MODULE_DIR / "saved_models"
REPORTS_DIR = MODULE_DIR / "reports"


def _build_pipeline_for_spec(
    spec,
    text_col: Optional[str],
    numeric_cols: list[str],
    categorical_cols: list[str],
    n_train: int,
) -> Pipeline:
    min_df = 5 if n_train >= 1000 else 2
    reduce_dim = 50 if (spec.needs_svd and text_col) else None
    prep = build_feature_preprocessor(
        text_col=text_col,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        min_df=min_df,
        reduce_dim=reduce_dim,
        non_negative=spec.non_negative,
    )
    steps = list(prep.steps)
    if spec.needs_dense:
        steps.append(("to_dense", make_dense_step()))
    steps.append(("clf", spec.estimator_fn()))
    return Pipeline(steps)


def train_and_evaluate_split(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    dataset_tag: str,
    text_col: Optional[str] = "text",
    feature_cols: Optional[list[str]] = None,
    tune_hyperparams: bool = False,
    include_slow: bool = True,
    cv_folds: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train all classic ML models on a leak-free split and save .joblib artifacts."""
    feature_cols = list(feature_cols or [])
    numeric_cols, categorical_cols = split_feature_types(train_df, feature_cols)
    input_cols = ([text_col] if text_col else []) + numeric_cols + categorical_cols

    X_train = train_df[input_cols]
    y_train = train_df["label"].values
    X_test = test_df[input_cols]
    y_test = test_df["label"].values

    out_dir = SAVED_MODELS_DIR / dataset_tag
    out_dir.mkdir(parents=True, exist_ok=True)

    specs = get_classic_ml_models(include_slow=include_slow)
    results = []
    best_pipeline = None
    best_row = None

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)

    for spec in specs:
        t0 = time.perf_counter()
        pipe = _build_pipeline_for_spec(
            spec=spec,
            text_col=text_col,
            numeric_cols=numeric_cols,
            categorical_cols=categorical_cols,
            n_train=len(train_df),
        )

        cv_f1 = None
        try:
            if tune_hyperparams and spec.param_grid:
                search = GridSearchCV(
                    pipe,
                    param_grid=spec.param_grid,
                    cv=cv,
                    scoring="f1",
                    n_jobs=-1,
                    refit=True,
                )
                search.fit(X_train, y_train)
                pipe = search.best_estimator_
                cv_f1 = float(search.best_score_)
            else:
                if len(train_df) >= 30:
                    cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1", n_jobs=-1)
                    cv_f1 = float(cv_scores.mean())
                pipe.fit(X_train, y_train)
        except Exception as exc:
            print(f"[{dataset_tag}] Skipping {spec.name}: {exc}")
            continue

        elapsed = time.perf_counter() - t0
        row = evaluate_model(
            pipeline=pipe,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            model_name=spec.name,
            dataset_tag=dataset_tag,
            train_seconds=elapsed,
            cv_f1=cv_f1,
        )
        results.append(row)

        model_path = out_dir / f"{spec.name}.joblib"
        joblib.dump(
            {
                "pipeline": pipe,
                "input_cols": input_cols,
                "text_col": text_col,
                "numeric_cols": numeric_cols,
                "categorical_cols": categorical_cols,
                "model_name": spec.name,
                "dataset_tag": dataset_tag,
                "metrics": row,
            },
            model_path,
            compress=3,
        )

        # Prefer models with overfit_status == "OK" and highest test_f1
        if best_row is None:
            best_row = row
            best_pipeline = pipe
        else:
            curr_ok = row["overfit_status"] == "OK"
            best_ok = best_row["overfit_status"] == "OK"
            if (curr_ok and not best_ok) or (curr_ok == best_ok and row["test_f1"] > best_row["test_f1"]):
                best_row = row
                best_pipeline = pipe

        print(
            f"[{dataset_tag}] {spec.name:22s} | TrainF1={row['train_f1']:.4f} "
            f"CV_F1={str(row['cv_f1']):6s} TestF1={row['test_f1']:.4f} "
            f"Gap={row['overfit_gap']:+.4f} ({row['overfit_status']})",
            flush=True,
        )

    if best_pipeline is not None and best_row is not None:
        joblib.dump(
            {
                "pipeline": best_pipeline,
                "input_cols": input_cols,
                "text_col": text_col,
                "numeric_cols": numeric_cols,
                "categorical_cols": categorical_cols,
                "model_name": best_row["model"],
                "dataset_tag": dataset_tag,
                "metrics": best_row,
            },
            out_dir / "best_model.joblib",
            compress=3,
        )
        cat_rows = evaluate_by_category(
            pipeline=best_pipeline,
            test_df=test_df,
            feature_cols=numeric_cols + categorical_cols,
            text_col=text_col,
            model_name=best_row["model"],
            dataset_tag=dataset_tag,
        )
    else:
        cat_rows = []

    return pd.DataFrame(results), pd.DataFrame(cat_rows)


def run_workspace_training(tune: bool = False, include_slow: bool = True) -> None:
    """Train on the assigned Roman Urdu datasets (Sentiment Contradiction, Context, Pragmatic Cues)."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    all_reports = []
    all_cat_reports = []

    for tag, langs in [
        ("roman_urdu", ("roman_urdu",)),
    ]:
        print(f"\n=== Loading dataset: {tag} ===", flush=True)
        df = load_workspace_datasets(
            languages=langs,
            categories=("sentiment_contradiction", "context", "pragmatic_cues"),
            deduplicate=True,
        )
        if df.empty:
            print(f"No rows found for {tag}, skipping.")
            continue

        train_df, test_df = make_leak_free_split(df, test_size=0.2, random_state=42)
        print(
            f"[{tag}] Train={len(train_df)} (pos={int(train_df['label'].sum())}), "
            f"Test={len(test_df)} (pos={int(test_df['label'].sum())})"
        )
        rep_df, cat_df = train_and_evaluate_split(
            train_df=train_df,
            test_df=test_df,
            dataset_tag=tag,
            text_col="text",
            feature_cols=[],
            tune_hyperparams=tune,
            include_slow=include_slow,
        )
        if not rep_df.empty:
            all_reports.append(rep_df)
        if not cat_df.empty:
            all_cat_reports.append(cat_df)

    if all_reports:
        final_rep = pd.concat(all_reports, ignore_index=True).sort_values(
            ["dataset", "test_f1"], ascending=[True, False]
        )
        final_rep.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)
        print(f"\nSaved comparison report to {REPORTS_DIR / 'model_comparison.csv'}")

    if all_cat_reports:
        final_cat = pd.concat(all_cat_reports, ignore_index=True)
        final_cat.to_csv(REPORTS_DIR / "category_breakdown.csv", index=False)
        print(f"Saved category breakdown to {REPORTS_DIR / 'category_breakdown.csv'}")


def run_external_training(
    csv_path: str,
    tag: str = "external",
    text_col: Optional[str] = None,
    label_col: Optional[str] = None,
    feature_cols: Optional[list[str]] = None,
    tune: bool = False,
) -> None:
    """Train on an external team CSV (Case A, Case B, or Case B2)."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    df, resolved_text, _, resolved_features = load_external_dataset(
        csv_path, text_col=text_col, label_col=label_col, feature_cols=feature_cols
    )
    train_df, test_df = make_leak_free_split(df, test_size=0.2, random_state=42)
    rep_df, _ = train_and_evaluate_split(
        train_df=train_df,
        test_df=test_df,
        dataset_tag=tag,
        text_col=resolved_text,
        feature_cols=resolved_features,
        tune_hyperparams=tune,
    )
    rep_df.to_csv(REPORTS_DIR / f"{tag}_comparison.csv", index=False)
    meta = {
        "tag": tag,
        "text_col": resolved_text,
        "feature_cols": resolved_features,
        "train_rows": len(train_df),
        "test_rows": len(test_df),
    }
    (REPORTS_DIR / f"{tag}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train all classic ML sarcasm models.")
    parser.add_argument("--external-csv", type=str, default=None, help="Path to external team CSV.")
    parser.add_argument("--tag", type=str, default="external", help="Model group tag for external CSV.")
    parser.add_argument("--text-col", type=str, default=None, help="Text column name (optional).")
    parser.add_argument("--label-col", type=str, default=None, help="Label column name (optional).")
    parser.add_argument("--tune", action="store_true", help="Enable GridSearchCV hyperparameter tuning.")
    parser.add_argument("--fast", action="store_true", help="Skip slower SVC_RBF and GradientBoosting.")
    args = parser.parse_args()

    if args.external_csv:
        run_external_training(
            csv_path=args.external_csv,
            tag=args.tag,
            text_col=args.text_col,
            label_col=args.label_col,
            tune=args.tune,
        )
    else:
        run_workspace_training(tune=args.tune, include_slow=not args.fast)


if __name__ == "__main__":
    main()
