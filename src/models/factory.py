"""Model factory for experiment levels."""
from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
import xgboost as xgb
import lightgbm as lgb


def get_model(
    name: str,
    samp_id: str = "samp_A",
    params: dict | None = None,
    random_state: int = 42,
):
    params = params or {}
    cw = "balanced"
    if name == "logreg":
        return LogisticRegression(
            class_weight=cw,
            max_iter=2000,
            random_state=random_state,
            **{k: v for k, v in params.items() if k in ("C", "penalty", "solver")},
        )
    if name == "rf":
        return RandomForestClassifier(
            class_weight=cw,
            n_estimators=params.get("n_estimators", 300),
            max_depth=params.get("max_depth", None),
            min_samples_leaf=params.get("min_samples_leaf", 1),
            random_state=random_state,
            n_jobs=-1,
        )
    if name == "xgboost":
        spw = params.pop("scale_pos_weight", None)
        return xgb.XGBClassifier(
            n_estimators=params.get("n_estimators", 200),
            max_depth=params.get("max_depth", 5),
            learning_rate=params.get("learning_rate", 0.05),
            subsample=params.get("subsample", 0.8),
            colsample_bytree=params.get("colsample_bytree", 0.8),
            min_child_weight=params.get("min_child_weight", 1),
            reg_alpha=params.get("reg_alpha", 0),
            reg_lambda=params.get("reg_lambda", 1),
            scale_pos_weight=spw,
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=-1,
            verbosity=0,
        )
    if name == "lightgbm":
        kw = dict(
            n_estimators=params.get("n_estimators", 200),
            num_leaves=params.get("num_leaves", 31),
            learning_rate=params.get("learning_rate", 0.05),
            min_child_samples=params.get("min_child_samples", 10),
            subsample=params.get("subsample", 0.8),
            colsample_bytree=params.get("colsample_bytree", 0.8),
            random_state=random_state,
            n_jobs=-1,
            verbose=-1,
        )
        if samp_id == "samp_F" or params.get("is_unbalance"):
            kw["is_unbalance"] = True
        if "scale_pos_weight" in params:
            kw["scale_pos_weight"] = params["scale_pos_weight"]
        return lgb.LGBMClassifier(**kw)
    raise ValueError(f"Unknown model: {name}")
