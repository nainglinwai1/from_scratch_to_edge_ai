"""Shared helpers for the Week 3 demos and exercises.

The helpers derive every path from this file's location, so they work whether a
notebook is launched from the module root, ``demos/``, ``exercises/``, or
``exercises/solutions/``. No absolute paths are hard-coded or printed.

The preprocessing choices mirror the Session 1 lesson:

* ``Sleep_Pattern`` is a rule-based categorical feature derived from
  ``Sleep_Hours``: Short (< 6 h), Typical (6-8 h inclusive), Long (> 8 h).
  Raw ``Sleep_Hours`` is not used directly in the model matrix; the features are
  the four columns in ``NUM_COLS`` plus two one-hot sleep indicators.
* Median imputation, one-hot encoding, and standardisation are all fitted on
  the training rows only.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
PASS_THRESHOLD = 70
TARGET = "Final_Exam_Score"
NUM_COLS = [
    "Study_Hours",
    "Attendance_Percentage",
    "Previous_Exam_Scores",
    "Assignment_Completion",
]
CAT_COL = "Sleep_Pattern"

DEMOS_DIR = Path(__file__).resolve().parent
DATA_PATH = DEMOS_DIR / "data" / "student_performance_dataset.csv"
ARTIFACTS_DIR = DEMOS_DIR / "artifacts"


def add_sleep_pattern(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with the rule-based ``Sleep_Pattern`` column added."""
    out = df.copy()
    out[CAT_COL] = np.select(
        [out["Sleep_Hours"] < 6, out["Sleep_Hours"] <= 8],
        ["Short", "Typical"],
        default="Long",
    )
    return out


def add_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with ``Sleep_Pattern`` and the binary ``Pass`` target."""
    out = add_sleep_pattern(df)
    out["Pass"] = (out[TARGET] >= PASS_THRESHOLD).astype(int)
    return out


def load_data() -> pd.DataFrame:
    """Load the practice dataset with the derived feature and target."""
    return add_targets(pd.read_csv(DATA_PATH))


def split_train_test(
    df: pd.DataFrame, test_size: float = 0.2, random_state: int = SEED
):
    """Stratified train/test split on the ``Pass`` target."""
    return train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df["Pass"],
    )


def split_train_val(
    train_df: pd.DataFrame, test_size: float = 0.3, random_state: int = SEED
):
    """Stratified split of the training rows into train and validation parts."""
    return train_test_split(
        train_df,
        test_size=test_size,
        random_state=random_state,
        stratify=train_df["Pass"],
    )


def fit_preprocessor(train_df: pd.DataFrame) -> dict:
    """Fit imputer, one-hot encoder, and scaler on training rows only."""
    imputer = SimpleImputer(strategy="median").fit(train_df[NUM_COLS])
    encoder = OneHotEncoder(
        sparse_output=False, handle_unknown="ignore", drop="first"
    ).fit(train_df[[CAT_COL]])

    num = pd.DataFrame(
        imputer.transform(train_df[NUM_COLS]),
        columns=NUM_COLS,
        index=train_df.index,
    )
    cat = pd.DataFrame(
        encoder.transform(train_df[[CAT_COL]]),
        columns=encoder.get_feature_names_out([CAT_COL]),
        index=train_df.index,
    )
    features = pd.concat([num, cat], axis=1)
    scaler = StandardScaler().fit(features)

    return {
        "imputer": imputer,
        "encoder": encoder,
        "scaler": scaler,
        "feature_names": list(features.columns),
        "train_features": features,
        "train_scaled": scaler.transform(features),
    }


def transform_features(prep: dict, df: pd.DataFrame, scale: bool = False):
    """Apply a fitted preprocessor to new rows.

    Returns a DataFrame of numeric features when ``scale=False`` (suitable for
    tree models) or a scaled NumPy array when ``scale=True`` (suitable for
    logistic regression and KNN).
    """
    num = pd.DataFrame(
        prep["imputer"].transform(df[NUM_COLS]),
        columns=NUM_COLS,
        index=df.index,
    )
    cat = pd.DataFrame(
        prep["encoder"].transform(df[[CAT_COL]]),
        columns=prep["encoder"].get_feature_names_out([CAT_COL]),
        index=df.index,
    )
    features = pd.concat([num, cat], axis=1)[prep["feature_names"]]
    if scale:
        return prep["scaler"].transform(features)
    return features


def classification_metrics(y_true, y_pred) -> dict:
    """Return the course classification metrics for positive class 1."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(
            precision_score(y_true, y_pred, pos_label=1, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, y_pred, pos_label=1, zero_division=0)
        ),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "confusion_matrix": cm.tolist(),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def regression_metrics(y_true, y_pred) -> dict:
    """Return MAE, MSE, RMSE, R-squared, and the SSE/SST components."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    errors = y_true - y_pred
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "n": int(len(y_true)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "r2": float(r2_score(y_true, y_pred)),
        "sse": float(np.sum(errors**2)),
        "sst": float(np.sum((y_true - y_true.mean()) ** 2)),
    }
