"""Precompute dashboard artifacts for faster Streamlit load."""
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import ARTIFACTS_DIR
from src.dashboard.analytics import (
    build_stat_comparison_table,
    compute_feature_analysis,
    enrich_misclassifications,
    load_experiments,
)

ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

exp = load_experiments()
exp.to_csv(ARTIFACTS_DIR / "dashboard_experiments_enriched.csv", index=False)

stats = build_stat_comparison_table()
stats.to_csv(ARTIFACTS_DIR / "dashboard_stat_vs_l0.csv", index=False)

fa = compute_feature_analysis()
if "error" not in fa:
    fa["feature_importance"].to_csv(ARTIFACTS_DIR / "feature_importance.csv", index=False)
    fa["pass_fail_stats"].to_csv(ARTIFACTS_DIR / "feature_pass_fail_stats.csv", index=False)
    fa["mutual_info_top"].to_csv(ARTIFACTS_DIR / "mutual_info_top.csv", index=False)
    joblib.dump(fa, ARTIFACTS_DIR / "feature_analysis.joblib")

mis = enrich_misclassifications()
mis.to_csv(ARTIFACTS_DIR / "misclassified_enriched.csv", index=False)

print("Dashboard artifacts saved to artifacts/")
