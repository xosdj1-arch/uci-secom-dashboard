"""Train champion model on CV pool and evaluate hold-out once."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import ARTIFACTS_DIR, RESULTS_DIR
from src.data_loader import load_secom, split_holdout_cv
from src.metrics import compute_metrics, optimal_threshold_f1
from src.models.factory import get_model
from src.preprocessing import build_full_pipeline


def train_champion_from_experiments(
    experiments_csv: Path | None = None,
    metric: str = "f1_fail",
):
    exp_path = experiments_csv or RESULTS_DIR / "experiments.csv"
    exp = pd.read_csv(exp_path)
    sort_col = metric if metric in exp.columns else "fold_f1_mean"
    row = exp.sort_values(sort_col, ascending=False).iloc[0]

    X, y, _ = load_secom()
    X_cv, X_hold, y_cv, y_hold = split_holdout_cv(X, y)

    mp = {}
    if row["model"] == "xgboost" and row.get("samp_id") == "samp_F":
        mp["scale_pos_weight"] = (len(y_cv) - y_cv.sum()) / max(y_cv.sum(), 1)

    clf = get_model(row["model"], samp_id=row["samp_id"], params=mp)
    pipe = build_full_pipeline(
        clf,
        miss_id=row["miss_id"],
        out_id=row["out_id"],
        feat_id=row["feat_id"],
        feat_k=int(row["feat_k"]),
        samp_id=row["samp_id"],
    )
    pipe.fit(X_cv.values, y_cv.values)

    # OOF threshold on CV pool
    from src.experiments.oof_trainer import run_oof_cv

    oof = run_oof_cv(
        X_cv,
        y_cv,
        experiment_id="champion_refit",
        model_name=row["model"],
        miss_id=row["miss_id"],
        out_id=row["out_id"],
        feat_id=row["feat_id"],
        feat_k=int(row["feat_k"]),
        samp_id=row["samp_id"],
        level="champion",
    )
    threshold = oof["threshold"]

    proba_hold = pipe.predict_proba(X_hold.values)[:, 1]
    pred_hold = (proba_hold >= threshold).astype(int)
    hold_metrics = compute_metrics(y_hold.values, pred_hold, proba_hold)
    hold_metrics["threshold"] = threshold

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, ARTIFACTS_DIR / "champion_pipeline.joblib")
    with open(ARTIFACTS_DIR / "champion_config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "experiment_id": row["experiment_id"],
                "threshold": threshold,
                "holdout_metrics": hold_metrics,
                "config": {k: (None if pd.isna(v) else v) for k, v in row.to_dict().items()},
            },
            f,
            indent=2,
            default=str,
        )

    # Misclassified on hold-out
    mis = X_hold.copy()
    mis["y_true"] = y_hold.values
    mis["y_pred"] = pred_hold
    mis["y_proba"] = proba_hold
    mis["error_type"] = "TN"
    mis.loc[(mis["y_true"] == 1) & (mis["y_pred"] == 0), "error_type"] = "FN"
    mis.loc[(mis["y_true"] == 0) & (mis["y_pred"] == 1), "error_type"] = "FP"
    mis.loc[(mis["y_true"] == 1) & (mis["y_pred"] == 1), "error_type"] = "TP"
    err = mis[mis["error_type"].isin(["FN", "FP"])]
    err.to_csv(ARTIFACTS_DIR / "misclassified_samples.csv", index=False)

    return hold_metrics, row


if __name__ == "__main__":
    m, r = train_champion_from_experiments()
    print("Champion:", r["experiment_id"])
    print("Hold-out:", m)
