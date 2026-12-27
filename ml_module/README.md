# Sarcasm Detection — Machine Learning Module (`ml_module`)

Standalone, anti-overfitting Classic ML module for **English** and **Roman Urdu** sarcasm detection (no Deep Learning). Designed to plug into other teams' Data Mining modules.

## Features
- **Classic ML Models (19+):** Logistic Regression, LinearSVC, SVC (RBF), SGDClassifier, RidgeClassifier, PassiveAggressive, MultinomialNB, ComplementNB, BernoulliNB, Decision Tree, Random Forest, Extra Trees, Bagging, AdaBoost, GradientBoosting, HistGradientBoosting, KNN, VotingEnsemble, StackingEnsemble (+ optional XGBoost, LightGBM, CatBoost).
- **Anti-Overfitting Built-in:**
  - Respects existing Train/Test splits & removes duplicates before splitting.
  - TF-IDF + Scalers + SVD fit strictly on Training folds inside `Pipeline`.
  - Frequency caps (`min_df`, `max_df`, `max_features`), tree depth/leaf limits, L2 regularization, and early stopping.
  - Explicit `overfit_gap = train_f1 - test_f1` check (`OVERFIT_RISK` if > 0.05).

## Usage

### 1. Train on Workspace Datasets (English, Roman Urdu, Combined)
```bash
python -m ml_module.train_all
```
- Saves all models to `ml_module/saved_models/<dataset_tag>/`
- Saves `best_model.joblib` (best non-overfitting model)
- Generates `ml_module/reports/model_comparison.csv` & `category_breakdown.csv`

### 2. Attach Other Teams' Data (Case A & Case B)
- **Case A (Cleaned CSV with `text` + `label`):**
  ```bash
  python -m ml_module.train_all --external-csv path/to/team_clean.csv --tag team_data
  ```
- **Case B (Text + Extracted Features + `label`) or Case B2 (Features-only + `label`):**
  Same command! `data_adapter.py` auto-detects extra numeric/categorical columns and merges them cleanly.

### 3. Use in Python / Backend / UI (Case C)
```python
from ml_module.predict import predict_sarcasm, predict_batch

res = predict_sarcasm("Wah meri qismat, coffee shirt par gir gayi XD", dataset_tag="roman_urdu")
print(res)
# {'prediction': 1, 'label': 'Sarcastic', 'confidence': 0.85, 'model_used': '...', 'mode': 'text_only'}
```

### 4. Optional REST API Server
```bash
uvicorn ml_module.predict:app --host 0.0.0.0 --port 8000
```
- `POST /predict` with `{"text": "...", "dataset_tag": "combined"}`
- `POST /predict/batch`
