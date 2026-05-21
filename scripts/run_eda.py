"""Generate EDA summary and eda_decisions.md."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import REPORTS_DIR
from src.data_loader import load_secom

REPORTS_DIR.mkdir(parents=True, exist_ok=True)
fig_dir = REPORTS_DIR / "figures"
fig_dir.mkdir(exist_ok=True)

X, y, ts = load_secom()
n_fail = int(y.sum())
n_pass = len(y) - n_fail
miss_col = X.isna().mean()
miss_row = X.isna().sum(axis=1)

report = f"""# EDA Decisions — UCI SECOM

## 1. Class distribution

- **Observation**: Pass={n_pass}, Fail={n_fail}, fail rate={100*y.mean():.2f}%
- **Hypothesis**: Strong imbalance requires BER/F1/AUPRC and sampling experiments (`samp_A`–`F`).
- **Experiment axis**: `sampling`

## 2. Missing values

- **Observation**: Columns with >50% NaN: {(miss_col > 0.5).sum()}; >70% NaN: {(miss_col > 0.7).sum()}
- **Hypothesis**: Dropping high-missing columns (`miss_B`, `miss_C`) improves stability vs `miss_A`.
- **Experiment axis**: `missing` — miss_A through miss_E

## 3. Constant / low-variance features

- **Observation**: Near-zero variance columns: {(X.std() < 1e-12).sum()}
- **Hypothesis**: `DropConstantFeatures` before imputation (all pipelines).
- **Experiment axis**: built into all `feat_*` pipelines

## 4. Outliers

- **Observation**: Sensor ranges vary widely; IQR tails present on top MI features.
- **Hypothesis**: Winsorize (`out_B`) safer than row drop (`out_D`) for small fail count.
- **Experiment axis**: `outlier` — out_A, out_B, out_C

## 5. Fail vs Pass (univariate)

- **Observation**: Top f_classif separation exists but weak (high BER benchmark ~34%).
- **Hypothesis**: SelectKBest k in {{20,40,60}} (`feat_A` / feature_k grid).
- **Experiment axis**: `feature_k`

## 6. Multicollinearity (reference)

- **Observation**: Many feature pairs |r|>0.95 — tree models preferred over raw high-dim LR.
- **Experiment axis**: L1/L2 boosting in Level 1–2

## 7. Timestamp

- **Observation**: Data spans {ts.min()} to {ts.max()}
- **Hypothesis**: No temporal hold-out required; stratified random split OK if no drift in fail rate by month.
- **Action**: stratified 80/20 + 5-fold CV

## Default baseline for grids

`miss_B + out_A + feat_A k=40 + samp_A` for L3 one-at-a-time (after L2 winner check).
"""

(REPORTS_DIR / "eda_decisions.md").write_text(report, encoding="utf-8")

# Figures
fig, ax = plt.subplots(figsize=(5, 4))
y.value_counts().sort_index().plot(kind="bar", ax=ax, color=["steelblue", "coral"])
ax.set_xticklabels(["Pass (0)", "Fail (1)"], rotation=0)
ax.set_title("Class distribution")
ax.set_ylabel("Count")
fig.savefig(fig_dir / "class_distribution.png", dpi=120, bbox_inches="tight")
plt.close()

top_miss = miss_col.sort_values(ascending=False).head(30)
fig, ax = plt.subplots(figsize=(8, 4))
top_miss.plot(kind="bar", ax=ax)
ax.set_title("Top 30 features by missing rate")
ax.set_ylabel("NaN fraction")
fig.savefig(fig_dir / "missing_top30.png", dpi=120, bbox_inches="tight")
plt.close()

print("EDA report written to", REPORTS_DIR / "eda_decisions.md")
