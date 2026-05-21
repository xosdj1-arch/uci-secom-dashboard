"""Project paths and reproducibility settings."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = PROJECT_ROOT / "data" / "raw" / "uci-secom.csv"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
FOLD_METRICS_DIR = RESULTS_DIR / "fold_metrics"
OOF_DIR = RESULTS_DIR / "oof"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
REPORTS_DIR = PROJECT_ROOT / "reports"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

RANDOM_STATE = 42
HOLDOUT_TEST_SIZE = 0.2
N_FOLDS = 5
PRIMARY_METRIC = "f1_fail"  # statistical tests primary
ENGINEERING_MIN_DELTA_F1 = 0.03

# Default baseline preprocessing (L0)
BASELINE_MISS = "miss_A"
BASELINE_OUT = "out_A"
BASELINE_FEAT = "feat_A"
BASELINE_FEAT_K = 40
BASELINE_SAMP = "samp_A"
