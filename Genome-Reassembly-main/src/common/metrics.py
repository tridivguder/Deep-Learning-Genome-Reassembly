"""metrics.py -- classification metrics of the repeat classifier (positive class = repeat, label 1).

panel() reproduces one row of full_metrics.py's table; metrics_at() reproduces seq_composition_and_breakdown.metrics_at
(used by block_cv_predictions.py / cv_fast.py for the per-fold numbers); table() = full_metrics.py over several CSVs.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, confusion_matrix,
                             matthews_corrcoef, precision_recall_fscore_support, roc_auc_score)


def metrics_at(y_true, prob, thr):
    pred = (prob >= thr).astype(int)
    p, r, f, _ = precision_recall_fscore_support(y_true, pred, labels=[0, 1], zero_division=0)
    return {"thr": float(thr), "unique_P": p[0], "unique_R": r[0], "unique_F1": f[0],
            "repeat_P": p[1], "repeat_R": r[1], "repeat_F1": f[1],
            "MCC": matthews_corrcoef(y_true, pred), "AUROC": roc_auc_score(y_true, prob)}


def scored(d):
    """Rows full_metrics.py scores: labelled (0/1) with a genomic position (fold >= 0)."""
    return d[(d.label.isin([0, 1])) & (d.fold >= 0)]


def panel(y, p, fold=None, thr=0.5):
    """Metric panel as in full_metrics.py (without its 'model' key). fold: block group per row, for MCC_fold_mean / std."""
    y = np.asarray(y).astype(int); p = np.asarray(p)
    pred = (p >= thr).astype(int)
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    fm = []
    if fold is not None:
        fold = np.asarray(fold)
        fm = [matthews_corrcoef(y[fold == f], pred[fold == f]) for f in sorted(pd.unique(fold))]
    return {"n": len(y), "repeat_share": round(y.mean(), 3),
            "accuracy": accuracy_score(y, pred), "balanced_acc": balanced_accuracy_score(y, pred),
            "repeat_P": pr[1], "repeat_R": rc[1], "repeat_F1": f1[1],
            "unique_P": pr[0], "unique_R": rc[0], "unique_F1": f1[0],
            "macro_P": pr.mean(), "macro_R": rc.mean(), "macro_F1": f1.mean(),
            "MCC": matthews_corrcoef(y, pred), "MCC_fold_mean": np.mean(fm) if fm else float("nan"),
            "MCC_fold_std": np.std(fm, ddof=1) if len(fm) > 1 else float("nan"),
            "AUROC": roc_auc_score(y, p), "AUPRC_repeat": average_precision_score(y, p),
            "TN": tn, "FP": fp, "FN": fn, "TP": tp}


def table(paths, names=None, thr=0.5):
    """full_metrics.py's table, unrounded (full_metrics.py saves T.round(4).to_csv(<out>_table.csv, index=False))."""
    names = names or [p.split("/")[-1].replace("_preds.csv", "") for p in paths]
    rows = []
    for name, path in zip(names, paths):
        d = scored(pd.read_csv(path))
        rows.append({"model": name, **panel(d.label.values, d.prob.values, d.fold.values, thr)})
    return pd.DataFrame(rows)
