"""Universal Prediction & Integration API (Case A, B, B2, and C).

Provides:
  - `predict_sarcasm(text, extra_features=None, dataset_tag="combined", model_name="best")`
  - `predict_batch(items, ...)`
  - Optional FastAPI server (`uvicorn ml_module.predict:app --port 8000`)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Sequence

import joblib
import numpy as np
import pandas as pd

SAVED_MODELS_DIR = Path(__file__).resolve().parent / "saved_models"
_MODEL_CACHE: dict[Path, dict[str, Any]] = {}


def _load_bundle(dataset_tag: str = "roman_urdu", model_name: str = "best") -> dict[str, Any]:
    filename = "best_model.joblib" if model_name == "best" else f"{model_name}.joblib"
    path = SAVED_MODELS_DIR / dataset_tag / filename
    if not path.exists():
        # Graceful fallback if requested tag isn't trained yet
        for fallback_tag in ("roman_urdu", "external"):
            alt = SAVED_MODELS_DIR / fallback_tag / filename
            if alt.exists():
                path = alt
                break
    if not path.exists():
        raise FileNotFoundError(
            f"Saved model not found at {path}. Run `python -m ml_module.train_all` first."
        )
    if path not in _MODEL_CACHE:
        _MODEL_CACHE[path] = joblib.load(path)
    return _MODEL_CACHE[path]


def _extract_confidence(pipeline: Any, X: pd.DataFrame, pred: int) -> float:
    if hasattr(pipeline, "predict_proba"):
        try:
            probs = pipeline.predict_proba(X)[0]
            return round(float(probs[pred]), 4)
        except Exception:
            pass
    if hasattr(pipeline, "decision_function"):
        try:
            score = float(pipeline.decision_function(X)[0])
            prob_like = 1.0 / (1.0 + np.exp(-score))
            conf = prob_like if pred == 1 else (1.0 - prob_like)
            return round(float(conf), 4)
        except Exception:
            pass
    return 1.0


def predict_sarcasm(
    text: Optional[str] = None,
    extra_features: Optional[dict[str, Any]] = None,
    dataset_tag: str = "roman_urdu",
    model_name: str = "best",
) -> dict[str, Any]:
    """Predict sarcasm for a single input (supports text-only, text+features, or features-only)."""
    bundle = _load_bundle(dataset_tag=dataset_tag, model_name=model_name)
    pipeline = bundle["pipeline"]
    text_col = bundle.get("text_col")
    numeric_cols = bundle.get("numeric_cols", [])
    categorical_cols = bundle.get("categorical_cols", [])
    input_cols = bundle["input_cols"]

    row: dict[str, Any] = {}
    if text_col:
        row[text_col] = "" if text is None else str(text).strip()

    extra = extra_features or {}
    for col in numeric_cols:
        row[col] = extra.get(col, np.nan)
    for col in categorical_cols:
        row[col] = extra.get(col, "missing")

    df_in = pd.DataFrame([row])[input_cols]
    pred = int(pipeline.predict(df_in)[0])
    conf = _extract_confidence(pipeline, df_in, pred)

    mode = (
        "text_and_features"
        if (text_col and (numeric_cols or categorical_cols))
        else ("text_only" if text_col else "features_only")
    )

    return {
        "prediction": pred,
        "label": "Sarcastic" if pred == 1 else "Non-Sarcastic",
        "confidence": conf,
        "model_used": bundle.get("model_name", model_name),
        "dataset_tag": bundle.get("dataset_tag", dataset_tag),
        "mode": mode,
        "analytics": bundle.get("metrics", {}),
    }


APPROVED_MODELS = ("SVM", "XGBoost", "RandomForest", "GradientBoost", "DecisionTree")


def predict_all_models(
    text: Optional[str] = None,
    extra_features: Optional[dict[str, Any]] = None,
    dataset_tag: str = "roman_urdu",
) -> list[dict[str, Any]]:
    """Run all 5 approved models and return each model's individual prediction."""
    outputs = []
    for m_name in APPROVED_MODELS:
        try:
            outputs.append(
                predict_sarcasm(
                    text=text,
                    extra_features=extra_features,
                    dataset_tag=dataset_tag,
                    model_name=m_name,
                )
            )
        except FileNotFoundError:
            continue
    return outputs


def predict_batch(
    items: Sequence[str | dict[str, Any]],
    dataset_tag: str = "roman_urdu",
    model_name: str = "best",
) -> list[dict[str, Any]]:
    """Predict sarcasm for a batch of strings or feature dicts."""
    results = []
    for item in items:
        if isinstance(item, str):
            results.append(predict_sarcasm(text=item, dataset_tag=dataset_tag, model_name=model_name))
        else:
            text = item.get("text")
            extra = {k: v for k, v in item.items() if k != "text"}
            results.append(
                predict_sarcasm(
                    text=text,
                    extra_features=extra or None,
                    dataset_tag=dataset_tag,
                    model_name=model_name,
                )
            )
    return results


# --- Optional FastAPI server for cross-language / Frontend-Backend & UI integration ---
try:
    import io
    import tempfile
    from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles
    from pydantic import BaseModel

    from ml_module.data_adapter import (
        COMMON_TEXT_COLS,
        _detect_column,
        load_external_dataset,
        load_workspace_datasets,
        make_leak_free_split,
    )
    from ml_module.train_all import REPORTS_DIR, train_and_evaluate_split

    UI_DIR = Path(__file__).resolve().parent.parent / "ui"
    app = FastAPI(title="KIET Sarcasm Detection ML Studio", version="1.0.0")

    if UI_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(UI_DIR)), name="static")

    class PredictRequest(BaseModel):
        text: Optional[str] = None
        extra_features: Optional[dict[str, Any]] = None
        dataset_tag: str = "roman_urdu"
        model_name: str = "best"

    class BatchRequest(BaseModel):
        items: list[str | dict[str, Any]]
        dataset_tag: str = "roman_urdu"
        model_name: str = "best"

    @app.get("/")
    def serve_ui():
        index_path = UI_DIR / "index.html"
        if index_path.exists():
            return FileResponse(str(index_path))
        return {"message": "KIET Sarcasm Detection ML API is running."}

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/workspace-preview")
    def api_workspace_preview(dataset: str = "roman_urdu") -> dict[str, Any]:
        df = load_workspace_datasets(
            languages=("roman_urdu",),
            categories=("sentiment_contradiction", "context", "pragmatic_cues"),
            deduplicate=True,
        )
        preview = df[["text", "label", "language", "category"]].head(5).to_dict(orient="records")
        return {
            "name": "Roman Urdu (Sentiment Contradiction, Context, Pragmatic Cues)",
            "rows": int(len(df)),
            "cols": int(len(df.columns)),
            "text_col": "text",
            "label_col": "label",
            "feature_cols": [],
            "columns": ["text", "label", "language", "category"],
            "preview": preview,
        }

    @app.post("/api/upload-preview")
    async def api_upload_preview(request: Request) -> dict[str, Any]:
        form = await request.form()
        files = form.getlist("files")
        categories = [str(c) for c in form.getlist("categories")]
        if not files:
            raise HTTPException(status_code=400, detail="No CSV files uploaded.")
        frames = []
        all_features: list[str] = []
        resolved_text = None
        names = []
        for idx, f in enumerate(files):
            raw = await f.read()
            fname = getattr(f, "filename", None) or f"file_{idx + 1}.csv"
            try:
                df_raw = pd.read_csv(io.BytesIO(raw), low_memory=False)
                df_clean, text_col, _, feature_cols = load_external_dataset(df_raw)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"{fname}: {exc}") from exc
            cat_name = categories[idx] if idx < len(categories) else fname
            df_clean["category"] = cat_name
            if text_col:
                resolved_text = "text"
            for fc in feature_cols:
                if fc not in all_features:
                    all_features.append(fc)
            frames.append(df_clean)
            names.append(fname)

        merged = pd.concat(frames, ignore_index=True)
        if resolved_text and resolved_text in merged.columns:
            merged = merged.drop_duplicates(subset=[resolved_text, "label"]).reset_index(drop=True)

        preview_cols = ([resolved_text] if resolved_text else []) + ["label", "category"] + all_features[:3]
        preview_cols = [c for c in preview_cols if c in merged.columns]
        preview = merged[preview_cols].head(5).fillna("").to_dict(orient="records")
        return {
            "name": " + ".join(names),
            "rows": int(len(merged)),
            "cols": int(len(merged.columns)),
            "text_col": resolved_text,
            "label_col": "label",
            "feature_cols": all_features,
            "columns": preview_cols,
            "preview": preview,
        }

    @app.post("/api/train-external")
    async def api_train_external(request: Request) -> dict[str, Any]:
        form = await request.form()
        files = form.getlist("files")
        categories = [str(c) for c in form.getlist("categories")]
        tag = str(form.get("tag") or "external")
        if not files:
            raise HTTPException(status_code=400, detail="No CSV files uploaded.")
        try:
            frames = []
            all_features: list[str] = []
            resolved_text = None
            for idx, f in enumerate(files):
                raw = await f.read()
                with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
                    tmp.write(raw)
                    tmp_path = Path(tmp.name)
                df_part, text_col, _, feature_cols = load_external_dataset(tmp_path)
                tmp_path.unlink(missing_ok=True)
                cat_name = categories[idx] if idx < len(categories) else f"module_{idx + 1}"
                df_part["category"] = cat_name
                if text_col:
                    resolved_text = "text"
                for fc in feature_cols:
                    if fc not in all_features:
                        all_features.append(fc)
                frames.append(df_part)

            df = pd.concat(frames, ignore_index=True)
            if resolved_text and resolved_text in df.columns:
                df = df.drop_duplicates(subset=[resolved_text, "label"]).reset_index(drop=True)

            train_df, test_df = make_leak_free_split(df, test_size=0.2, random_state=42)
            rep_df, _ = train_and_evaluate_split(
                train_df=train_df,
                test_df=test_df,
                dataset_tag=tag,
                text_col=resolved_text,
                feature_cols=all_features,
                tune_hyperparams=False,
                include_slow=True,
            )
            REPORTS_DIR.mkdir(parents=True, exist_ok=True)
            rep_df.to_csv(REPORTS_DIR / f"{tag}_comparison.csv", index=False)
            _MODEL_CACHE.clear()
            return {"status": "ok", "results": rep_df.fillna("").to_dict(orient="records")}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/reports")
    def api_reports(dataset: str = "roman_urdu") -> dict[str, Any]:
        ext_path = REPORTS_DIR / f"{dataset}_comparison.csv"
        main_path = REPORTS_DIR / "model_comparison.csv"
        if ext_path.exists():
            df = pd.read_csv(ext_path)
        elif main_path.exists():
            df = pd.read_csv(main_path)
            df = df[df["dataset"] == dataset]
        else:
            raise HTTPException(status_code=404, detail="No saved reports found yet.")
        if df.empty:
            raise HTTPException(status_code=404, detail=f"No report rows for {dataset}.")
        return {"dataset": dataset, "results": df.fillna("").to_dict(orient="records")}

    @app.post("/api/batch-csv")
    async def api_batch_csv(
        file: UploadFile = File(...),
        dataset_tag: str = Form("roman_urdu"),
        model_name: str = Form("best"),
    ) -> dict[str, Any]:
        raw = await file.read()
        try:
            df = pd.read_csv(io.BytesIO(raw), low_memory=False)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid CSV: {exc}") from exc

        text_col = _detect_column(df.columns, COMMON_TEXT_COLS)
        results = []
        for _, row in df.iterrows():
            text_val = str(row[text_col]) if text_col and pd.notna(row[text_col]) else None
            extra = {
                c: (None if pd.isna(row[c]) else row[c])
                for c in df.columns
                if c != text_col and c.lower() not in {"label", "sarcastic", "sarcasm"}
            }
            all_preds = predict_all_models(
                text=text_val,
                extra_features=extra or None,
                dataset_tag=dataset_tag,
            )
            best_pred = predict_sarcasm(
                text=text_val,
                extra_features=extra or None,
                dataset_tag=dataset_tag,
                model_name=model_name,
            )
            best_pred["text"] = text_val or ""
            best_pred["models"] = {p["model_used"]: p for p in all_preds}
            results.append(best_pred)
        return {"results": results}

    @app.post("/predict/all-models")
    def api_predict_all_models(req: PredictRequest) -> dict[str, Any]:
        results = predict_all_models(
            text=req.text,
            extra_features=req.extra_features,
            dataset_tag=req.dataset_tag,
        )
        if not results:
            raise HTTPException(status_code=404, detail="No trained models found. Train models first.")
        return {"dataset_tag": req.dataset_tag, "models": results}

    @app.post("/predict")
    def api_predict(req: PredictRequest) -> dict[str, Any]:
        try:
            return predict_sarcasm(
                text=req.text,
                extra_features=req.extra_features,
                dataset_tag=req.dataset_tag,
                model_name=req.model_name,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/predict/batch")
    def api_predict_batch(req: BatchRequest) -> list[dict[str, Any]]:
        try:
            return predict_batch(
                items=req.items,
                dataset_tag=req.dataset_tag,
                model_name=req.model_name,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

except ImportError:
    app = None
