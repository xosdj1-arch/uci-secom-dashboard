"""Preprocessing factories for SECOM experiment grid."""
from __future__ import annotations

import numpy as np
import pandas as pd
from imblearn.over_sampling import ADASYN, SMOTE
from imblearn.combine import SMOTETomek
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif, RFECV
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class DropHighMissingCols(BaseEstimator, TransformerMixin):
    def __init__(self, threshold=0.5):
        self.threshold = threshold
        self.keep_idx_ = None

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        miss = np.isnan(X).mean(axis=0)
        self.keep_idx_ = np.where(miss <= self.threshold)[0]
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float)[:, self.keep_idx_]


class DropConstantFeatures(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.keep_idx_ = []
        for j in range(X.shape[1]):
            col = X[:, j]
            col = col[~np.isnan(col)]
            if len(col) == 0:
                continue
            if np.nanstd(col) > 1e-12 and len(np.unique(col)) > 1:
                self.keep_idx_.append(j)
        self.keep_idx_ = np.array(self.keep_idx_, dtype=int)
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float)[:, self.keep_idx_]


class WinsorizeIQR(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        q1 = np.nanpercentile(X, 25, axis=0)
        q3 = np.nanpercentile(X, 75, axis=0)
        iqr = q3 - q1
        self.lower_ = q1 - 1.5 * iqr
        self.upper_ = q3 + 1.5 * iqr
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float).copy()
        return np.clip(X, self.lower_, self.upper_)


class ZScoreOutlierToMedian(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.medians_ = np.nanmedian(X, axis=0)
        self.stds_ = np.nanstd(X, axis=0)
        self.stds_[self.stds_ < 1e-12] = 1.0
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float).copy()
        z = np.abs((X - self.medians_) / self.stds_)
        mask = z > 3
        for j in range(X.shape[1]):
            X[mask[:, j], j] = self.medians_[j]
        return X


class RowFilterIsolationForest(BaseEstimator, TransformerMixin):
    def __init__(self, contamination=0.05, random_state=42):
        self.contamination = contamination
        self.random_state = random_state
        self.mask_ = None

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        X_fill = np.nan_to_num(X, nan=np.nanmedian(X, axis=0))
        iso = IsolationForest(
            contamination=self.contamination,
            random_state=self.random_state,
        )
        pred = iso.fit_predict(X_fill)
        self.mask_ = pred == 1
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float)[self.mask_]


def _imputer(miss_id: str):
    if miss_id == "miss_D":
        return KNNImputer(n_neighbors=5)
    if miss_id == "miss_E":
        try:
            from sklearn.experimental import enable_iterative_imputer  # noqa: F401
            from sklearn.impute import IterativeImputer
            return IterativeImputer(max_iter=5, random_state=42)
        except Exception:
            return SimpleImputer(strategy="median")
    return SimpleImputer(strategy="median")


def _feature_steps(feat_id: str, k: int = 40):
    if feat_id == "feat_B":
        return [
            ("select", SelectKBest(mutual_info_classif, k=k)),
        ]
    if feat_id == "feat_C":
        return [
            ("select", SelectKBest(f_classif, k=k)),
            ("pca", PCA(n_components=0.95, random_state=42)),
        ]
    if feat_id == "feat_D":
        return [
            ("select", SelectKBest(f_classif, k=k)),
            (
                "rfecv",
                RFECV(
                    LogisticRegression(max_iter=1000, class_weight="balanced"),
                    step=1,
                    cv=3,
                    scoring="f1",
                    min_features_to_select=10,
                    n_jobs=-1,
                ),
            ),
        ]
    return [("select", SelectKBest(f_classif, k=k))]


def _sampler(samp_id: str, random_state=42):
    if samp_id == "samp_B":
        return SMOTE(k_neighbors=5, random_state=random_state)
    if samp_id == "samp_C":
        return SMOTETomek(random_state=random_state)
    if samp_id == "samp_D":
        return ImbPipeline([
            ("under", RandomUnderSampler(random_state=random_state)),
            ("smote", SMOTE(k_neighbors=5, random_state=random_state)),
        ])
    if samp_id == "samp_E":
        return ADASYN(random_state=random_state)
    return None


def build_preprocessing_pipeline(
    miss_id: str = "miss_A",
    out_id: str = "out_A",
    feat_id: str = "feat_A",
    feat_k: int = 40,
    samp_id: str = "samp_A",
) -> list[tuple[str, object]]:
    """Steps before classifier: impute -> outlier -> scale -> FS. SMOTE applied separately."""
    steps = []
    if miss_id in ("miss_B", "miss_C", "miss_D", "miss_E"):
        th = 0.7 if miss_id == "miss_C" else 0.5
        steps.append(("drop_miss", DropHighMissingCols(threshold=th)))
    steps.append(("drop_const", DropConstantFeatures()))
    steps.append(("impute", _imputer(miss_id)))
    if out_id == "out_B":
        steps.append(("winsor", WinsorizeIQR()))
    elif out_id == "out_C":
        steps.append(("zout", ZScoreOutlierToMedian()))
    steps.append(("scale", StandardScaler()))
    steps.extend(_feature_steps(feat_id, k=feat_k))
    return steps


def build_full_pipeline(
    model,
    miss_id: str = "miss_A",
    out_id: str = "out_A",
    feat_id: str = "feat_A",
    feat_k: int = 40,
    samp_id: str = "samp_A",
):
    """Preprocess + optional SMOTE + model."""
    pre_steps = build_preprocessing_pipeline(miss_id, out_id, feat_id, feat_k, samp_id)
    sampler = _sampler(samp_id)
    if sampler is not None:
        return ImbPipeline(pre_steps + [("sampler", sampler), ("clf", model)])
    return Pipeline(pre_steps + [("clf", model)])
