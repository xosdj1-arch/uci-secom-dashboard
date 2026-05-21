# Misclassification analysis and improvement directions

> **항목별 설명**: [`보고서_가이드.md`](보고서_가이드.md) §7 — BER/F1, FN/FP, hold-out vs OOF.

**Champion (OOF selection):** `L3_sampling_samp_F` — LightGBM, `miss_B`, `feat_A` k=40, `scale_pos_weight` (samp_F).

## Hold-out performance (single evaluation)

| Metric | Value |
|--------|-------|
| BER | 0.444 |
| F1 (Fail) | 0.167 |
| AUPRC | 0.128 |
| AUROC | 0.685 |
| Threshold (OOF-tuned) | 0.025 |

## Error breakdown (hold-out)

| Type | Count | Meaning |
|------|-------|---------|
| FN | 17 | Defect escaped — highest operational risk |
| FP | 23 | False alarm — rework / line stop cost |

See `artifacts/misclassified_samples.csv` for row-level sensor values and probabilities.

## Findings from experiment grid

1. **SMOTE (`samp_B`, `samp_C`)** raised fold F1 vs baseline but OOF F1 did not beat `samp_F` + `scale_pos_weight`; check FP inflation when lowering threshold.
2. **`miss_B`** (drop columns with >50% NaN) slightly improved BER vs `miss_A`.
3. **IQR winsorization (`out_B`)** did not beat baseline on OOF F1.
4. **L4 tuning** on `samp_F` did not surpass L3 OOF F1 — keep L3 config unless hold-out policy favors recall.

## Recommended next steps

- Threshold sweep on OOF: maximize recall subject to max FP rate.
- Calibration (Platt / isotonic) on OOF probabilities.
- Ensemble LightGBM + LogisticRegression (L0) for FN reduction.
- Permutation importance on FN subset in `notebooks/02_experiment_analysis.ipynb` (optional).
