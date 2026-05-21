# EDA Decisions — UCI SECOM

> **항목별 설명(초보자용)**: [`보고서_가이드.md`](보고서_가이드.md) §5 참고 — 각 Observation / Hypothesis / Experiment axis 의미.

## 1. Class distribution

- **Observation**: Pass=1463, Fail=104, fail rate=6.64%
- **Hypothesis**: Strong imbalance requires BER/F1/AUPRC and sampling experiments (`samp_A`–`F`).
- **Experiment axis**: `sampling`

## 2. Missing values

- **Observation**: Columns with >50% NaN: 28; >70% NaN: 8
- **Hypothesis**: Dropping high-missing columns (`miss_B`, `miss_C`) improves stability vs `miss_A`.
- **Experiment axis**: `missing` — miss_A through miss_E

## 3. Constant / low-variance features

- **Observation**: Near-zero variance columns: 116
- **Hypothesis**: `DropConstantFeatures` before imputation (all pipelines).
- **Experiment axis**: built into all `feat_*` pipelines

## 4. Outliers

- **Observation**: Sensor ranges vary widely; IQR tails present on top MI features.
- **Hypothesis**: Winsorize (`out_B`) safer than row drop (`out_D`) for small fail count.
- **Experiment axis**: `outlier` — out_A, out_B, out_C

## 5. Fail vs Pass (univariate)

- **Observation**: Top f_classif separation exists but weak (high BER benchmark ~34%).
- **Hypothesis**: SelectKBest k in {20,40,60} (`feat_A` / feature_k grid).
- **Experiment axis**: `feature_k`

## 6. Multicollinearity (reference)

- **Observation**: Many feature pairs |r|>0.95 — tree models preferred over raw high-dim LR.
- **Experiment axis**: L1/L2 boosting in Level 1–2

## 7. Timestamp

- **Observation**: Data spans 2008-01-08 02:02:00 to 2008-12-10 18:47:00
- **Hypothesis**: No temporal hold-out required; stratified random split OK if no drift in fail rate by month.
- **Action**: stratified 80/20 + 5-fold CV

## Default baseline for grids

`miss_B + out_A + feat_A k=40 + samp_A` for L3 one-at-a-time (after L2 winner check).
