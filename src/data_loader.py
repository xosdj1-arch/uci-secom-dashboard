"""Load UCI SECOM dataset from Kaggle CSV export."""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.config import DATA_RAW, HOLDOUT_TEST_SIZE, N_FOLDS, RANDOM_STATE


def load_secom(csv_path=None) -> tuple[pd.DataFrame, pd.Series, pd.Series | None]:
    """
    Returns X (591 features), y (0=Pass, 1=Fail), timestamps (optional).
    Raw labels: -1 Pass, 1 Fail.
    """
    path = csv_path or DATA_RAW
    df = pd.read_csv(path)
    timestamps = pd.to_datetime(df["Time"], errors="coerce")
    y_raw = df["Pass/Fail"].astype(float)
    y = (y_raw == 1).astype(int)
    feature_cols = [c for c in df.columns if c not in ("Time", "Pass/Fail")]
    X = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    X.columns = [f"f_{c}" for c in X.columns]
    return X, y, timestamps


def split_holdout_cv(
    X: pd.DataFrame, y: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """80% CV pool + 20% hold-out test (stratified)."""
    X_cv, X_hold, y_cv, y_hold = train_test_split(
        X, y, test_size=HOLDOUT_TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    return (
        X_cv.reset_index(drop=True),
        X_hold.reset_index(drop=True),
        y_cv.reset_index(drop=True),
        y_hold.reset_index(drop=True),
    )


def get_cv_splits(y: pd.Series):
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    return list(skf.split(y, y))
