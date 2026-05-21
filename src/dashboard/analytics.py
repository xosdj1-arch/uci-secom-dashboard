"""Analytics helpers for SECOM Streamlit dashboard."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_selection import f_classif, mutual_info_classif
from src.config import ARTIFACTS_DIR, FOLD_METRICS_DIR, REPORTS_DIR, RESULTS_DIR
from src.data_loader import load_secom, split_holdout_cv
from src.stats_compare import adjacent_level_tests, paired_compare

METHOD_GLOSSARY = {
    "miss_A": "결측: 컬럼 제거 없음 + median impute",
    "miss_B": "결측: NaN>50% 컬럼 제거 + median",
    "miss_C": "결측: NaN>70% 컬럼 제거 + median",
    "miss_D": "결측: miss_B + KNN imputer",
    "out_A": "이상치: 처리 없음",
    "out_B": "이상치: IQR winsorize",
    "out_C": "이상치: |z|>3 → median 대체",
    "samp_A": "불균형: class_weight balanced",
    "samp_B": "불균형: SMOTE",
    "samp_C": "불균형: SMOTETomek",
    "samp_F": "불균형: scale_pos_weight (LGBM/XGB)",
    "feat_A": "특성: SelectKBest f_classif",
}


def load_champion_config() -> dict:
    p = ARTIFACTS_DIR / "champion_config.json"
    if not p.exists():
        return {}
    text = p.read_text(encoding="utf-8")
    # Invalid JSON NaN from pandas export
    text = text.replace(": NaN", ": null").replace(": nan", ": null")
    return json.loads(text)


def load_experiments() -> pd.DataFrame:
    df = pd.read_csv(RESULTS_DIR / "experiments.csv")
    df["method_summary"] = (
        df["miss_id"].map(METHOD_GLOSSARY)
        + " | "
        + df["samp_id"].map(lambda x: METHOD_GLOSSARY.get(x, x))
    )
    return df.sort_values("f1_fail", ascending=False)


def build_stat_comparison_table() -> pd.DataFrame:
    exp = load_experiments()
    ids = exp["experiment_id"].tolist()
    rows = []
    base = "L0"
    champ = exp.iloc[0]["experiment_id"]
    for eid in ids:
        if eid == base or not (FOLD_METRICS_DIR / f"{eid}.csv").exists():
            continue
        try:
            r = paired_compare(base, eid, "f1_fail")
            r["vs"] = "L0"
            r["experiment_id"] = eid
            rows.append(r)
        except Exception:
            pass
    if champ != base and (FOLD_METRICS_DIR / champ).exists():
        rows.append({**paired_compare(base, champ, "f1_fail"), "vs": "L0", "experiment_id": champ})
    return pd.DataFrame(rows)


def adjacent_level_summary() -> dict[str, pd.DataFrame]:
    order = [x for x in ["L0", "L1", "L2_xgb", "L2_lgbm", "L4_lgbm_tuned"] if (FOLD_METRICS_DIR / f"{x}.csv").exists()]
    out = {}
    if len(order) >= 2:
        for m in ("f1_fail", "ber", "auprc"):
            try:
                out[m] = adjacent_level_tests(order, metric=m)
            except Exception:
                pass
    return out


def interpret_experiments(exp: pd.DataFrame) -> str:
    lines = [
        "### 방법론별 효과 요약",
        "",
        "**Level (모델)**",
        "- L0 LogReg: 베이스라인, OOF F1 약 0.20 — 선형 한계.",
        "- L1 RF: fold F1이 0에 가깝게 붕괴 — 소수 불량·고차원에서 불안정.",
        "- L2 LightGBM/XGB: BER 개선, 트리 기반 비선형이 유리.",
        "",
        "**결측 (miss)**",
        "- `miss_B`(50% 이상 결측 컬럼 제거)가 BER·안정성 측면에서 기본 대비 소폭 유리한 경향.",
        "",
        "**샘플링 (samp)**",
        "- SMOTE(`samp_B/C`): fold F1은 올라가나 OOF F1·BER은 챔피언보다 낮은 경우 다수 — FP 증가·임계값 민감.",
        "- `samp_F`(scale_pos_weight): OOF F1 최고(≈0.24), Accuracy는 낮아지나 불량 검출 trade-off에 유리.",
        "",
        "**이상치 (out)**",
        "- IQR(`out_B`), Z-score(`out_C`)는 OOF 기준 일관된 이득 없음.",
        "",
        "**특성 수 k**",
        "- k=20/60은 k=40 대비 이득 제한적 — 40 전후가 적절.",
        "",
        "**통계 검정**",
        "- 인접 Level 간 대부분 p>0.05 (n=5 fold) — 개선은 있으나 **소표본으로 유의성 확정 어려움**.",
        "- hold-out 1회 평가로 외부 검증 필요.",
    ]
    best = exp.iloc[0]
    lines.append(f"\n**현재 챔피언**: `{best['experiment_id']}` — F1(OOF)={best['f1_fail']:.3f}, BER={best['ber']:.3f}")
    return "\n".join(lines)


def future_experiment_ideas() -> str:
    return """
### 향후 실험 제안
1. **임계값 정책**: OOF에서 Recall≥0.5 제약 하 Precision 최대화 vs F1 최대화 비교.
2. **캘리브레이션**: Platt / Isotonic 후 AUPRC·BER 재평가.
3. **앙상블**: L3 `samp_F` LGBM + L0 LogReg soft voting (FN 감소 목표).
4. **특성**: 상위 MI 40개 고정 + 공정 구간(시간) 블록 CV.
5. **라벨 감사**: 오분류 탭에서 FN⊂Pass 프로파일 케이스 수동 검토 후 재라벨링.
6. **miss_E**: IterativeImputer — 시간 허용 시 1회 ablation.
"""


def _get_selected_feature_names(pipe, X: pd.DataFrame) -> list[str]:
    """Map fitted preprocessing steps back to original column names."""
    names = np.asarray(X.columns)
    for step_name, trans in pipe.steps:
        if step_name in ("clf", "sampler"):
            break
        if hasattr(trans, "keep_idx_") and trans.keep_idx_ is not None:
            names = names[trans.keep_idx_]
        elif hasattr(trans, "get_support"):
            names = names[trans.get_support()]
    return list(names)


def load_feature_analysis_bundle() -> dict:
    """Load precomputed feature analysis (Cloud-friendly: CSV/joblib, no training)."""
    bundle_path = ARTIFACTS_DIR / "feature_analysis.joblib"
    if bundle_path.exists():
        return joblib.load(bundle_path)

    fi_path = ARTIFACTS_DIR / "feature_importance.csv"
    if not fi_path.exists():
        return compute_feature_analysis()

    fi = pd.read_csv(fi_path)
    pf_path = ARTIFACTS_DIR / "feature_pass_fail_stats.csv"
    mi_path = ARTIFACTS_DIR / "mutual_info_top.csv"
    pf = pd.read_csv(pf_path) if pf_path.exists() else pd.DataFrame()
    mi = pd.read_csv(mi_path) if mi_path.exists() else pd.DataFrame()
    top_feats = fi.head(15)["feature"].tolist()
    bottom_feats = fi.tail(15)["feature"].tolist()

    corr = pd.DataFrame()
    from src.config import DATA_RAW

    if DATA_RAW.exists() and len(top_feats) >= 2:
        X, y, _ = load_secom()
        valid = [f for f in top_feats[:12] if f in X.columns]
        if len(valid) >= 2:
            corr = X[valid].fillna(X[valid].median()).corr()

    return {
        "feature_importance": fi,
        "pass_fail_stats": pf,
        "mutual_info_top": mi,
        "corr_top": corr,
        "top_features": top_feats,
        "bottom_features": bottom_feats,
    }


def compute_feature_analysis() -> dict:
    X, y, ts = load_secom()
    cfg = load_champion_config()
    pipe_path = ARTIFACTS_DIR / "champion_pipeline.joblib"
    if not pipe_path.exists():
        return {"error": "champion_pipeline.joblib missing"}

    pipe = joblib.load(pipe_path)
    X_cv, X_hold, y_cv, y_hold = split_holdout_cv(X, y)

    pipe.fit(X_cv, y_cv)
    sel_names = _get_selected_feature_names(pipe, X_cv)
    clf = pipe.named_steps["clf"]
    imp = np.asarray(getattr(clf, "feature_importances_", []))
    if len(sel_names) != len(imp):
        sel_names = [f"dim_{i}" for i in range(len(imp))]

    fi = pd.DataFrame({
        "feature": sel_names,
        "importance_mean": imp,
        "importance_std": np.zeros(len(imp)),
    }).sort_values("importance_mean", ascending=False)

    top_n = 15
    bottom_n = 15
    top_feats = fi.head(top_n)["feature"].tolist()
    bottom_feats = fi.tail(bottom_n)["feature"].tolist()

    # Raw column stats Pass vs Fail
    raw_cols = [c for c in top_feats + bottom_feats if c in X.columns]
    compare_rows = []
    for col in raw_cols:
        a = X.loc[y == 0, col].dropna()
        b = X.loc[y == 1, col].dropna()
        if len(a) < 10 or len(b) < 10:
            continue
        u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        compare_rows.append({
            "feature": col,
            "pass_median": a.median(),
            "fail_median": b.median(),
            "pass_mean": a.mean(),
            "fail_mean": b.mean(),
            "mw_pvalue": p,
            "in_top_importance": col in top_feats,
        })
    compare_df = pd.DataFrame(compare_rows)

    # Global MI on raw (sample for speed)
    X_fill = X.fillna(X.median())
    mi = mutual_info_classif(X_fill, y, random_state=42)
    mi_df = pd.DataFrame({"feature": X.columns, "mi": mi}).sort_values("mi", ascending=False).head(30)

    valid_top = [f for f in top_feats if f in X.columns]
    corr = (
        X_fill[valid_top[:12]].corr()
        if len(valid_top) >= 2
        else pd.DataFrame()
    )

    return {
        "feature_importance": fi,
        "pass_fail_stats": compare_df,
        "mutual_info_top": mi_df,
        "corr_top": corr,
        "top_features": top_feats,
        "bottom_features": bottom_feats,
    }


def enrich_misclassifications(margin_near: float = 0.05, margin_far: float = 0.15) -> pd.DataFrame:
    mis_path = ARTIFACTS_DIR / "misclassified_samples.csv"
    if not mis_path.exists():
        return pd.DataFrame()

    mis = pd.read_csv(mis_path)
    cfg = load_champion_config()
    thr = cfg.get("threshold", 0.5)
    mis["threshold"] = thr
    mis["margin"] = (mis["y_proba"] - thr).abs()
    mis["near_threshold"] = mis["margin"] < margin_near

    def bucket(row):
        if row["error_type"] == "FN":
            if row["near_threshold"]:
                return "FN_아쉬운오류(임계값근접)"
            if row["margin"] >= margin_far:
                return "FN_확신있게놓침"
            return "FN_중간"
        if row["error_type"] == "FP":
            if row["near_threshold"]:
                return "FP_아쉬운오류(임계값근접)"
            if row["margin"] >= margin_far:
                return "FP_확신있게오판"
            return "FP_중간"
        return row["error_type"]

    mis["error_bucket"] = mis.apply(bucket, axis=1)

    tops: list[str] = []
    fi_path = ARTIFACTS_DIR / "feature_importance.csv"
    if fi_path.exists():
        tops = pd.read_csv(fi_path).head(8)["feature"].tolist()
    else:
        fa = load_feature_analysis_bundle()
        if "error" not in fa and fa.get("top_features"):
            tops = fa["top_features"][:8]
    tops = [f for f in tops if f in mis.columns]
    if tops:
        X, y, _ = load_secom()
        pass_med = X.loc[y == 0, tops].median()
        fail_med = X.loc[y == 1, tops].median()

        def label_suspicion(row):
            if row["error_type"] != "FN":
                return "낮음"
            d_pass = np.nanmean(np.abs(row[tops].values - pass_med.values))
            d_fail = np.nanmean(np.abs(row[tops].values - fail_med.values))
            if d_pass < d_fail * 0.85:
                return "높음(패스와유사)"
            if d_pass < d_fail:
                return "중간"
            return "낮음"

        mis["label_noise_suspicion"] = mis.apply(label_suspicion, axis=1)
    else:
        mis["label_noise_suspicion"] = "미계산"

    return mis.sort_values("margin")


def misclassification_insights(mis: pd.DataFrame) -> str:
    if mis.empty:
        return "오분류 데이터 없음. `python -m src.train_final` 실행 필요."
    vc = mis["error_bucket"].value_counts()
    susp = mis[mis.get("label_noise_suspicion", "") == "높음(패스와유사)"]
    lines = [
        "### 오분류 패턴",
        "",
        str(vc.to_string()),
        "",
        f"- **임계값 근접 오류**: {mis['near_threshold'].sum()}건 — threshold 조정으로 일부 구제 가능.",
        f"- **라벨 의심(FN)**: {len(susp)}건 — 센서 프로파일이 Pass에 가까움, 현장 재검토 권장.",
        "",
        "### FN vs FP",
        "- **FN(놓침)**: 불량 유출 리스크 → recall 우선 threshold, hard example mining.",
        "- **FP(오판)**: 재검사 비용 → precision 개선, out_B 외 공정별 정상 범위.",
        "",
        "### 모델 고도화 방향",
        "1. FN_확신있게놓침: 추가 센서/파생특성, 2단계 모델(필터+분류).",
        "2. FP_확신있게오판: 정상 군집 학습, anomaly score 결합.",
        "3. 라벨 감사 후 semi-supervised 재학습.",
    ]
    return "\n".join(lines)
