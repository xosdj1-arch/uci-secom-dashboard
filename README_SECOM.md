# UCI SECOM — Semiconductor Pass/Fail Prediction

## Setup

```powershell
pip install -r requirements.txt
# Kaggle: set KAGGLE_USERNAME and KAGGLE_API_TOKEN in .env
```

## Data

```powershell
kaggle datasets download -d paresh2047/uci-semcom -p data/raw --unzip
```

## Workflow

| Step | Command |
|------|---------|
| EDA | `python scripts/run_eda.py` |
| L0–L2 | `python -m src.experiments.run_experiments --level L0,L1,L2_xgb,L2_lgbm` |
| L3 grids | `python -m src.experiments.run_experiments --grid missing` (also `sampling`, `outlier`, `feature_k`) |
| L4 tune | `python -m src.experiments.run_l4_tuning` |
| Statistics | `python -m src.stats_compare` |
| Champion + hold-out | `python -m src.train_final` |
| Dashboard | `streamlit run streamlit_app.py` |
| Streamlit Cloud | Main file: `streamlit_app.py` · `requirements.txt` |

## Outputs

- `results/experiments.csv` — all OOF metrics
- `results/fold_metrics/`, `results/oof/` — per experiment
- `reports/eda_decisions.md`, `reports/statistical_validation.md`
- **`reports/보고서_가이드.md`** — 보고서·지표·실험 코드 **항목별 초보자 설명** (한국어)
- `artifacts/champion_pipeline.joblib`, `artifacts/misclassified_samples.csv`

## Primary metrics

BER, F1 (Fail), AUPRC (primary), AUROC (secondary). Hold-out 20% used once after model selection.
