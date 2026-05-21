"""L4: lightweight RandomizedSearch on best L3 config (inner 3-fold)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.config import RESULTS_DIR
from src.data_loader import load_secom, split_holdout_cv
from src.experiments.oof_trainer import run_oof_cv
from src.models.factory import get_model
from src.preprocessing import build_full_pipeline


def main():
    exp = pd.read_csv(RESULTS_DIR / "experiments.csv")
    best = exp.sort_values("f1_fail", ascending=False).iloc[0]
    print("Tuning from:", best["experiment_id"])

    X, y, _ = load_secom()
    X_cv, _, y_cv, _ = split_holdout_cv(X, y)

    clf = get_model("lightgbm", samp_id=best["samp_id"])
    pipe = build_full_pipeline(
        clf,
        miss_id=best["miss_id"],
        out_id=best["out_id"],
        feat_id=best["feat_id"],
        feat_k=int(best["feat_k"]),
        samp_id=best["samp_id"],
    )
    param_dist = {
        "clf__num_leaves": [15, 31, 63],
        "clf__learning_rate": [0.01, 0.05, 0.1],
        "clf__min_child_samples": [5, 15, 25],
        "clf__subsample": [0.7, 0.9],
        "clf__colsample_bytree": [0.7, 0.9],
    }
    search = RandomizedSearchCV(
        pipe,
        param_distributions=param_dist,
        n_iter=12,
        cv=StratifiedKFold(3, shuffle=True, random_state=42),
        scoring="f1",
        n_jobs=-1,
        random_state=42,
        refit=True,
    )
    search.fit(X_cv.values, y_cv.values)
    bp = search.best_params_
    tuned_params = {k.replace("clf__", ""): v for k, v in bp.items()}

    r = run_oof_cv(
        X_cv,
        y_cv,
        experiment_id="L4_lgbm_tuned",
        model_name="lightgbm",
        miss_id=best["miss_id"],
        out_id=best["out_id"],
        feat_id=best["feat_id"],
        feat_k=int(best["feat_k"]),
        samp_id=best["samp_id"],
        model_params=tuned_params,
        level="L4",
    )
    r["best_params"] = str(tuned_params)
    df = pd.read_csv(RESULTS_DIR / "experiments.csv")
    df = pd.concat([df, pd.DataFrame([r])], ignore_index=True).drop_duplicates(
        subset=["experiment_id"], keep="last"
    )
    df.to_csv(RESULTS_DIR / "experiments.csv", index=False)
    print("L4 OOF:", r)


if __name__ == "__main__":
    main()
