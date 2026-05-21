"""Classification metrics for imbalanced SECOM (BER, F1, AUPRC, AUROC)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)


def balanced_error_rate(y_true, y_pred) -> float:
    """BER = (FPR + FNR) / 2."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    return (fpr + fnr) / 2.0


def compute_metrics(y_true, y_pred, y_proba) -> dict[str, float]:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_proba = np.asarray(y_proba)
    out = {
        "ber": balanced_error_rate(y_true, y_pred),
        "f1_fail": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "accuracy": accuracy_score(y_true, y_pred),
    }
    if len(np.unique(y_true)) > 1:
        out["auprc"] = average_precision_score(y_true, y_proba)
        out["auroc"] = roc_auc_score(y_true, y_proba)
    else:
        out["auprc"] = np.nan
        out["auroc"] = np.nan
    return out


def optimal_threshold_f1(y_true, y_proba) -> float:
    prec, rec, thr = precision_recall_curve(y_true, y_proba)
    f1s = np.where(
        (prec + rec) > 0,
        2 * prec * rec / (prec + rec),
        0.0,
    )
    if len(thr) == 0:
        return 0.5
    idx = int(np.argmax(f1s[:-1])) if len(f1s) > 1 else 0
    return float(thr[min(idx, len(thr) - 1)])
