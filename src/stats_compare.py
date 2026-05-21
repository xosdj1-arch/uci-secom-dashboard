"""Statistical comparison of SECOM experiments."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]  # Day3/
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import ENGINEERING_MIN_DELTA_F1, FOLD_METRICS_DIR, REPORTS_DIR


def holm_bonferroni(p_values: np.ndarray) -> np.ndarray:
    n = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.empty(n)
    for i, idx in enumerate(order):
        adjusted[idx] = min(1.0, p_values[idx] * (n - i))
    return adjusted


def paired_compare(
    exp_a: str, exp_b: str, metric: str = "f1_fail"
) -> dict:
    fa = pd.read_csv(FOLD_METRICS_DIR / f"{exp_a}.csv")
    fb = pd.read_csv(FOLD_METRICS_DIR / f"{exp_b}.csv")
    a = fa[metric].values
    b = fb[metric].values
    diff = a - b  # positive => A better for BER we invert in caller
    t_stat, t_p = stats.ttest_rel(a, b)
    try:
        w_stat, w_p = stats.wilcoxon(a, b)
    except ValueError:
        w_stat, w_p = np.nan, np.nan
    d = diff.mean() / diff.std() if diff.std() > 0 else 0.0
    return {
        "exp_a": exp_a,
        "exp_b": exp_b,
        "metric": metric,
        "mean_a": a.mean(),
        "mean_b": b.mean(),
        "delta_a_minus_b": diff.mean(),
        "t_pvalue": t_p,
        "wilcoxon_pvalue": w_p,
        "cohens_d_paired": d,
        "winner": exp_a if metric == "ber" and diff.mean() < 0 else (
            exp_a if diff.mean() > 0 else exp_b
        ),
    }


def adjacent_level_tests(level_order: list[str], metric: str = "f1_fail") -> pd.DataFrame:
    rows = []
    p_raw = []
    for i in range(len(level_order) - 1):
        r = paired_compare(level_order[i], level_order[i + 1], metric=metric)
        if metric == "ber":
            r["winner"] = level_order[i + 1] if r["delta_a_minus_b"] > 0 else level_order[i]
        else:
            r["winner"] = level_order[i + 1] if r["delta_a_minus_b"] < 0 else level_order[i]
        rows.append(r)
        p_raw.append(r["wilcoxon_pvalue"] if not np.isnan(r["wilcoxon_pvalue"]) else r["t_pvalue"])
    df = pd.DataFrame(rows)
    if len(p_raw):
        adj = holm_bonferroni(np.array(p_raw))
        df["p_adjusted"] = adj
        df["significant"] = adj < 0.05
        df["engineering_ok"] = np.abs(df["delta_a_minus_b"]) >= ENGINEERING_MIN_DELTA_F1
    return df


def write_report(experiments_path: Path, output_path: Path):
    exp = pd.read_csv(experiments_path)
    lines = ["# Statistical Validation Report\n"]
    level_order = ["L0", "L1", "L2_xgb", "L2_lgbm", "L4_lgbm_tuned"]
    present = [e for e in level_order if e in exp["experiment_id"].values]
    if len(present) >= 2:
        for metric in ("f1_fail", "ber", "auprc"):
            lines.append(f"\n## Adjacent levels — {metric}\n")
            df = adjacent_level_tests(present, metric=metric if metric != "auprc" else "f1_fail")
            if metric == "auprc" and "auprc" in pd.read_csv(FOLD_METRICS_DIR / f"{present[0]}.csv").columns:
                df = adjacent_level_tests(present, metric="auprc")
            lines.append(df.to_string(index=False))
            lines.append("\n")

    champ = exp.sort_values("f1_fail", ascending=False).iloc[0]
    if "L0" in present:
        lines.append("\n## Champion vs L0\n")
        r = paired_compare("L0", champ["experiment_id"], metric="f1_fail")
        lines.append(pd.DataFrame([r]).to_string(index=False))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiments", default=str(ROOT / "results" / "experiments.csv"))
    parser.add_argument("--output", default=str(ROOT / "reports" / "statistical_validation.md"))
    args = parser.parse_args()
    write_report(Path(args.experiments), Path(args.output))


if __name__ == "__main__":
    main()
