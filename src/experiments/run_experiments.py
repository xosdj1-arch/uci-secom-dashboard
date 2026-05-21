"""Batch experiment runner for SECOM."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import RESULTS_DIR
from src.data_loader import load_secom, split_holdout_cv
from src.experiments.oof_trainer import run_oof_cv


def load_grid():
    path = Path(__file__).parent / "experiment_grid.yaml"
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_level_experiments(X_cv, y_cv, levels: list[str], grid: dict) -> list[dict]:
    results = []
    for key, cfg in grid["levels"].items():
        if levels and key not in levels and not any(
            key.startswith(l) for l in levels
        ):
            continue
        exp_id = key
        r = run_oof_cv(
            X_cv,
            y_cv,
            experiment_id=exp_id,
            model_name=cfg["model"],
            miss_id=cfg.get("miss_id", "miss_A"),
            out_id=cfg.get("out_id", "out_A"),
            feat_id=cfg.get("feat_id", "feat_A"),
            feat_k=cfg.get("feat_k", 40),
            samp_id=cfg.get("samp_id", "samp_A"),
            level=key.split("_")[0] if "_" in key else key,
        )
        results.append(r)
    return results


def run_one_at_a_time(X_cv, y_cv, grid: dict, axis: str) -> list[dict]:
    base = grid["one_at_a_time_base"]
    results = []
    axes = {
        "missing": ("miss_id", grid["missing"]),
        "outlier": ("out_id", grid["outlier"]),
        "sampling": ("samp_id", grid["sampling"]),
        "feature_k": ("feat_k", grid["feature_k"]),
    }
    if axis not in axes:
        axes_to_run = axes.keys()
    else:
        axes_to_run = [axis]

    for ax_name in axes_to_run:
        param_key, values = axes[ax_name]
        for v in values:
            cfg = dict(base)
            if param_key == "feat_k":
                cfg["feat_k"] = v
            else:
                cfg[param_key] = v
            exp_id = f"L3_{ax_name}_{v}"
            r = run_oof_cv(
                X_cv,
                y_cv,
                experiment_id=exp_id,
                model_name=cfg["model"],
                miss_id=cfg["miss_id"],
                out_id=cfg["out_id"],
                feat_id=cfg["feat_id"],
                feat_k=cfg["feat_k"],
                samp_id=cfg["samp_id"],
                level="L3",
            )
            results.append(r)
            _append_results(results[-1:])
    return results


def _append_results(rows: list[dict]):
    if not rows:
        return
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "experiments.csv"
    df_new = pd.DataFrame(rows)
    if out_path.exists():
        prev = pd.read_csv(out_path)
        df = pd.concat([prev, df_new], ignore_index=True).drop_duplicates(
            subset=["experiment_id"], keep="last"
        )
    else:
        df = df_new
    df.to_csv(out_path, index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", default="L0,L1,L2_xgb,L2_lgbm")
    parser.add_argument("--grid", default="", help="preprocessing for one-at-a-time")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()

    X, y, _ = load_secom()
    X_cv, X_hold, y_cv, y_hold = split_holdout_cv(X, y)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    X_hold.to_parquet(RESULTS_DIR / "X_holdout.parquet", index=False)
    y_hold.to_frame("y").to_parquet(RESULTS_DIR / "y_holdout.parquet", index=False)

    grid = load_grid()
    results = []

    if args.grid:
        results.extend(run_one_at_a_time(X_cv, y_cv, grid, args.grid))
    else:
        levels = [s.strip() for s in args.level.split(",") if s.strip()]
        results.extend(run_level_experiments(X_cv, y_cv, levels, grid))
        if args.all:
            for ax in ("missing", "outlier", "sampling", "feature_k"):
                results.extend(run_one_at_a_time(X_cv, y_cv, grid, ax))

    df = pd.DataFrame(results)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "experiments.csv"
    if out_path.exists() and not args.all:
        prev = pd.read_csv(out_path)
        df = pd.concat([prev, df], ignore_index=True).drop_duplicates(
            subset=["experiment_id"], keep="last"
        )
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} experiments to {out_path}")
    print(df[["experiment_id", "oof_f1_mean" if "oof_f1_mean" in df.columns else "fold_f1_mean", "ber", "auprc"]].head(20))


if __name__ == "__main__":
    main()
