"""5-fold stratified CV with OOF predictions."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone

from src.config import FOLD_METRICS_DIR, N_FOLDS, OOF_DIR, RANDOM_STATE
from src.data_loader import get_cv_splits
from src.metrics import compute_metrics, optimal_threshold_f1
from src.models.factory import get_model
from src.preprocessing import (
    RowFilterIsolationForest,
    build_full_pipeline,
)


def _apply_row_filter(X, y, out_id: str):
    if out_id != "out_D":
        return X, y, np.arange(len(y))
    filt = RowFilterIsolationForest(random_state=RANDOM_STATE)
    filt.fit(X, y)
    idx = np.where(filt.mask_)[0]
    return X[idx], y.iloc[idx] if hasattr(y, "iloc") else y[idx], idx


def run_oof_cv(
    X: pd.DataFrame,
    y: pd.Series,
    experiment_id: str,
    model_name: str,
    miss_id: str = "miss_A",
    out_id: str = "out_A",
    feat_id: str = "feat_A",
    feat_k: int = 40,
    samp_id: str = "samp_A",
    model_params: dict | None = None,
    level: str = "",
) -> dict:
    X_arr = X.values
    y_arr = y.values
    splits = get_cv_splits(y)

    oof_proba = np.full(len(y), np.nan)
    fold_rows = []

    scale_pos_weight = None
    if model_name in ("xgboost", "lightgbm") and samp_id == "samp_F":
        model_params = dict(model_params or {})
        # set per-fold in loop

    for fold, (tr_idx, va_idx) in enumerate(splits):
        X_tr, y_tr = X_arr[tr_idx], y_arr[tr_idx]
        X_va = X_arr[va_idx]

        if out_id == "out_D":
            X_tr, y_tr, _ = _apply_row_filter(X_tr, pd.Series(y_tr), out_id)

        mp = dict(model_params or {})
        if model_name == "xgboost" and samp_id == "samp_F":
            n_pos = max(y_tr.sum(), 1)
            n_neg = len(y_tr) - n_pos
            mp["scale_pos_weight"] = n_neg / n_pos

        clf = get_model(model_name, samp_id=samp_id, params=mp)
        pipe = build_full_pipeline(
            clf, miss_id, out_id, feat_id, feat_k, samp_id
        )
        pipe.fit(X_tr, y_tr)
        proba = pipe.predict_proba(X_va)[:, 1]
        pred = (proba >= 0.5).astype(int)
        oof_proba[va_idx] = proba

        m = compute_metrics(y_arr[va_idx], pred, proba)
        m["fold"] = fold
        m["experiment_id"] = experiment_id
        fold_rows.append(m)

    threshold = optimal_threshold_f1(y_arr, oof_proba)
    oof_pred = (oof_proba >= threshold).astype(int)
    oof_metrics = compute_metrics(y_arr, oof_pred, oof_proba)
    oof_metrics["threshold"] = threshold
    oof_metrics["experiment_id"] = experiment_id
    oof_metrics["level"] = level
    oof_metrics["model"] = model_name
    oof_metrics["miss_id"] = miss_id
    oof_metrics["out_id"] = out_id
    oof_metrics["feat_id"] = feat_id
    oof_metrics["feat_k"] = feat_k
    oof_metrics["samp_id"] = samp_id

    fold_df = pd.DataFrame(fold_rows)
    FOLD_METRICS_DIR.mkdir(parents=True, exist_ok=True)
    OOF_DIR.mkdir(parents=True, exist_ok=True)
    fold_df.to_csv(FOLD_METRICS_DIR / f"{experiment_id}.csv", index=False)
    pd.DataFrame({
        "y_true": y_arr,
        "y_proba": oof_proba,
        "y_pred": oof_pred,
    }).to_parquet(OOF_DIR / f"{experiment_id}.parquet", index=False)

    return {
        **oof_metrics,
        "fold_ber_mean": fold_df["ber"].mean(),
        "fold_ber_std": fold_df["ber"].std(),
        "fold_f1_mean": fold_df["f1_fail"].mean(),
        "fold_f1_std": fold_df["f1_fail"].std(),
        "fold_auprc_mean": fold_df["auprc"].mean(),
        "fold_auroc_mean": fold_df["auroc"].mean(),
    }
