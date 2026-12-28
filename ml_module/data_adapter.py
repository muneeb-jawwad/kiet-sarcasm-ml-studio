"""Data adapter for loading workspace datasets and external team inputs (Case A, B, B2).

Reads existing CSVs in read-only mode and maps heterogeneous schemas into a
unified format without modifying any original dataset files.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent

COMMON_TEXT_COLS = [
    "text",
    "Text",
    "response",
    "tweet",
    "utterance",
    "urdu_text",
    "sentence",
    "comment",
]

COMMON_LABEL_COLS = [
    "label",
    "Label",
    "sarcastic",
    "Sarcastic",
    "is_sarcastic",
    "sarcasm",
    "class",
    "target",
    "y",
]

POSITIVE_LABEL_STRINGS = {
    "1",
    "1.0",
    "true",
    "yes",
    "sarcasm",
    "sarcastic",
    "sarc",
    "positive",
}

NEGATIVE_LABEL_STRINGS = {
    "0",
    "0.0",
    "false",
    "no",
    "not_sarcasm",
    "non-sarcastic",
    "non_sarcastic",
    "notsarcastic",
    "notsarc",
    "not sarcastic",
    "negative",
}


def normalize_label(value) -> Optional[int]:
    """Convert heterogeneous label representations to binary 0/1."""
    if pd.isna(value):
        return None
    if isinstance(value, (bool, np.bool_)):
        return int(value)
    if isinstance(value, (int, np.integer)):
        return 1 if int(value) == 1 else (0 if int(value) == 0 else None)
    if isinstance(value, (float, np.floating)):
        if value in (0.0, 1.0):
            return int(value)
        return None
    s = str(value).strip().lower()
    if s in POSITIVE_LABEL_STRINGS:
        return 1
    if s in NEGATIVE_LABEL_STRINGS:
        return 0
    return None


def _detect_column(columns: Sequence[str], candidates: Sequence[str]) -> Optional[str]:
    col_set = set(columns)
    for c in candidates:
        if c in col_set:
            return c
    lower_map = {c.lower(): c for c in columns}
    for c in candidates:
        if c.lower() in lower_map:
            return lower_map[c.lower()]
    return None


def _safe_read_csv(path: Path) -> pd.DataFrame:
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(path, encoding=enc, low_memory=False)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path, encoding="utf-8", errors="replace", low_memory=False)


def _build_unified_rows(
    df: pd.DataFrame,
    text_col: str,
    label_col: str,
    language: str,
    category: str,
    source_file: str,
    split: str = "unspecified",
    context_col: Optional[str] = None,
) -> pd.DataFrame:
    if text_col not in df.columns or label_col not in df.columns:
        return pd.DataFrame()

    out = pd.DataFrame()
    text_series = df[text_col].astype(str).str.strip()
    if context_col and context_col in df.columns:
        ctx_series = df[context_col].fillna("").astype(str).str.strip()
        # Keep context lightly separated if present, without leaking labels
        out["context"] = ctx_series
    else:
        out["context"] = ""

    out["text"] = text_series
    out["label"] = df[label_col].apply(normalize_label)
    out["language"] = language
    out["category"] = category
    out["split"] = split
    out["source_file"] = source_file

    out = out.dropna(subset=["label"])
    out = out[out["text"].str.len() > 1]
    out = out[out["text"].str.lower() != "nan"]
    out["label"] = out["label"].astype(int)
    return out


def _infer_language_from_path(rel_path: str) -> str:
    low = rel_path.lower()
    if "roman" in low:
        return "roman_urdu"
    if "urdu_sarcastic_dataset.csv" in low and "roman" not in low:
        return "urdu_script"
    return "english"


def _infer_category_from_path(rel_path: str) -> str:
    top = Path(rel_path).parts[0]
    mapping = {
        "Context Dataset": "context",
        "Pagmatic Cues": "pragmatic_cues",
        "Personality": "personality",
        "Relation": "relation",
        "Sentiment Contradiction": "sentiment_contradiction",
    }
    return mapping.get(top, "other")


def _infer_split_from_path(rel_path: str) -> str:
    low = rel_path.lower()
    if "testing" in low or "_test" in low or "\\test(" in low:
        return "test"
    if "training" in low or "train." in low or "\\train(" in low:
        return "train"
    return "unspecified"


def load_workspace_datasets(
    root: Path = WORKSPACE_ROOT,
    languages: Iterable[str] = ("roman_urdu",),
    categories: Iterable[str] = ("sentiment_contradiction", "context", "pragmatic_cues"),
    deduplicate: bool = True,
) -> pd.DataFrame:
    """Load and unify labeled CSV datasets for the assigned Roman Urdu modules.

    Excludes `Source/` and `ml_module/` directories. Does not modify any files.
    """
    frames = []
    target_langs = set(languages)
    target_cats = set(categories)

    for csv_path in sorted(root.rglob("*.csv")):
        rel = str(csv_path.relative_to(root))
        low_rel = rel.lower()
        if "\\source\\" in f"\\{low_rel}\\" or low_rel.startswith("ml_module\\"):
            continue

        lang = _infer_language_from_path(rel)
        if lang not in target_langs:
            continue

        cat = _infer_category_from_path(rel)
        if target_cats and cat not in target_cats:
            continue

        df = _safe_read_csv(csv_path)
        if df.empty:
            continue

        # Special handling for task_B / task_C files where multiple binary columns exist
        text_col = _detect_column(df.columns, COMMON_TEXT_COLS)
        label_col = _detect_column(df.columns, COMMON_LABEL_COLS)
        if not text_col or not label_col:
            continue

        context_col = "context" if "context" in df.columns else None
        unified = _build_unified_rows(
            df=df,
            text_col=text_col,
            label_col=label_col,
            language=lang,
            category=_infer_category_from_path(rel),
            source_file=rel,
            split=_infer_split_from_path(rel),
            context_col=context_col,
        )
        if not unified.empty:
            frames.append(unified)

    if not frames:
        return pd.DataFrame(
            columns=["text", "context", "label", "language", "category", "split", "source_file"]
        )

    combined = pd.concat(frames, ignore_index=True)

    if deduplicate:
        # Preserve explicit test rows first so duplicates don't leak from train -> test
        combined["_split_rank"] = combined["split"].map({"test": 0, "train": 1, "unspecified": 2})
        combined = combined.sort_values("_split_rank")
        combined["text_norm"] = combined["text"].str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
        combined = combined.drop_duplicates(subset=["text_norm", "language"], keep="first")
        combined = combined.drop(columns=["_split_rank", "text_norm"]).reset_index(drop=True)

    return combined


def load_external_dataset(
    source: Union[str, Path, pd.DataFrame],
    text_col: Optional[str] = None,
    label_col: Optional[str] = None,
    feature_cols: Optional[Sequence[str]] = None,
) -> Tuple[pd.DataFrame, Optional[str], Optional[str], list[str]]:
    """Unified loader for Case A (text-only), Case B (text + features), and Case B2 (features-only).

    Returns: (cleaned_df, resolved_text_col, resolved_label_col, resolved_feature_cols)
    """
    df = source.copy() if isinstance(source, pd.DataFrame) else _safe_read_csv(Path(source))
    if df.empty:
        raise ValueError("Input dataset is empty.")

    resolved_label = label_col or _detect_column(df.columns, COMMON_LABEL_COLS)
    if resolved_label is None or resolved_label not in df.columns:
        raise ValueError(f"Could not detect label column in {list(df.columns)}.")

    resolved_text = text_col if text_col is not None else _detect_column(df.columns, COMMON_TEXT_COLS)

    if feature_cols is not None:
        resolved_features = [c for c in feature_cols if c in df.columns]
    else:
        exclude = {resolved_label}
        if resolved_text:
            exclude.add(resolved_text)
        # Auto-detect numeric or low-cardinality categorical extra features
        resolved_features = [
            c
            for c in df.columns
            if c not in exclude
            and not c.lower().startswith("unnamed")
            and (
                pd.api.types.is_numeric_dtype(df[c])
                or (df[c].dtype == object and df[c].nunique(dropna=True) <= 25)
            )
        ]

    df = df.copy()
    df["label"] = df[resolved_label].apply(normalize_label)
    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)

    if resolved_text:
        df["text"] = df[resolved_text].fillna("").astype(str).str.strip()
        df = df[df["text"].str.len() > 1]

    return df.reset_index(drop=True), resolved_text, "label", resolved_features


def make_leak_free_split(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Create a leak-free train/test split respecting pre-existing train/test splits."""
    has_split = "split" in df.columns
    if has_split:
        explicit_train = df[df["split"] == "train"]
        explicit_test = df[df["split"] == "test"]
        unspecified = df[df["split"] == "unspecified"]
    else:
        explicit_train = df.iloc[0:0]
        explicit_test = df.iloc[0:0]
        unspecified = df

    train_parts = [explicit_train] if not explicit_train.empty else []
    test_parts = [explicit_test] if not explicit_test.empty else []

    if not unspecified.empty:
        if unspecified["label"].nunique() < 2 or len(unspecified) < 10:
            train_parts.append(unspecified)
        else:
            strat_key = unspecified["label"].astype(str)
            if "language" in unspecified.columns and unspecified["language"].nunique() > 1:
                candidate = unspecified["language"].astype(str) + "_" + strat_key
                if candidate.value_counts().min() >= 2:
                    strat_key = candidate
            splitter = StratifiedShuffleSplit(
                n_splits=1, test_size=test_size, random_state=random_state
            )
            tr_idx, te_idx = next(splitter.split(unspecified, strat_key))
            train_parts.append(unspecified.iloc[tr_idx])
            test_parts.append(unspecified.iloc[te_idx])

    train_df = pd.concat(train_parts, ignore_index=True) if train_parts else df.iloc[0:0]
    test_df = pd.concat(test_parts, ignore_index=True) if test_parts else df.iloc[0:0]

    # Final safety net: ensure no exact text overlap between train and test
    if not train_df.empty and not test_df.empty and "text" in train_df.columns:
        test_texts = set(test_df["text"].str.lower().str.strip())
        train_df = train_df[~train_df["text"].str.lower().str.strip().isin(test_texts)].reset_index(
            drop=True
        )

    return train_df, test_df
