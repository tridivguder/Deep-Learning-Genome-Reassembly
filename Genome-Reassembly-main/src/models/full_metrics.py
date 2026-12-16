"""
full_metrics.py -- the standard classification metrics for the repeat classifier, from held-out predictions.

Input: one or more block-CV prediction CSVs (id, prob, label, ...; from block_cv_predictions.py). Only labelled nodes
with a genomic position (fold >= 0) are scored, each by the model that never saw its block.
Positive class = repeat (label 1). Reported at threshold 0.5:
  accuracy, balanced accuracy, precision / recall / F1 for repeat and unique (and macro averages), MCC,
  AUROC, AUPRC (average precision for repeat), confusion matrix, plus per-fold MCC mean +/- std.
Also saves ROC and precision-recall curves for all inputs in one figure (needs matplotlib).

Usage:
  python full_metrics.py --preds cv_results/graph_21x_cv_all_preds.csv cv_results/graph_21x_cv_mlp_all_preds.csv \
         --names GraphSAGE MLP --out metrics_21x
Needs: numpy, pandas, scikit-learn (matplotlib for curves)
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, confusion_matrix,
                             matthews_corrcoef, precision_recall_curve, precision_recall_fscore_support, roc_auc_score,
                             roc_curve)
def _common(mod):   # E7: src/common/<mod>.py of this repo, found via realpath (works through the ~/work symlinks); None -> local copy
    import importlib, os as _o, sys as _s
    if _o.environ.get("DL_NO_COMMON"): return None   # DL_NO_COMMON=1 forces the local copy (used by the identical-output checks)
    src = _o.path.dirname(_o.path.dirname(_o.path.realpath(__file__)))
    _s.path.insert(0, src)
    try:
        m = importlib.import_module("common." + mod)
        ok = _o.path.normcase(_o.path.dirname(_o.path.realpath(m.__file__))) == _o.path.normcase(_o.path.join(src, "common"))
        return m if ok else None
    except Exception:
        return None
    finally:
        if src in _s.path: _s.path.remove(src)

ap = argparse.ArgumentParser()
ap.add_argument("--preds", nargs="+", required=True)
ap.add_argument("--names", nargs="+")
ap.add_argument("--thr", type=float, default=0.5)
ap.add_argument("--out", default="metrics")
a = ap.parse_args()
names = a.names or [p.split("/")[-1].replace("_preds.csv", "") for p in a.preds]
assert len(names) == len(a.preds)

rows, curves = [], {}
_mt = _common("metrics")
for name, path in zip(names, a.preds):
    d = pd.read_csv(path)
    d = d[(d.label.isin([0, 1])) & (d.fold >= 0)]
    y, p = d.label.values.astype(int), d.prob.values
    if _mt is not None:
        rows.append({"model": name, **_mt.panel(y, p, d.fold.values, a.thr)})
        curves[name] = (roc_curve(y, p), precision_recall_curve(y, p), roc_auc_score(y, p), average_precision_score(y, p))
        continue
    # local copy (same output; tests/test_common.py)
    pred = (p >= a.thr).astype(int)
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    fm = [matthews_corrcoef(y[d.fold.values == f], pred[d.fold.values == f]) for f in sorted(d.fold.unique())]
    rows.append({"model": name, "n": len(y), "repeat_share": round(y.mean(), 3),
                 "accuracy": accuracy_score(y, pred), "balanced_acc": balanced_accuracy_score(y, pred),
                 "repeat_P": pr[1], "repeat_R": rc[1], "repeat_F1": f1[1],
                 "unique_P": pr[0], "unique_R": rc[0], "unique_F1": f1[0],
                 "macro_P": pr.mean(), "macro_R": rc.mean(), "macro_F1": f1.mean(),
                 "MCC": matthews_corrcoef(y, pred), "MCC_fold_mean": np.mean(fm), "MCC_fold_std": np.std(fm, ddof=1) if len(fm) > 1 else float("nan"),
                 "AUROC": roc_auc_score(y, p), "AUPRC_repeat": average_precision_score(y, p),
                 "TN": tn, "FP": fp, "FN": fn, "TP": tp})
    curves[name] = (roc_curve(y, p), precision_recall_curve(y, p), roc_auc_score(y, p), average_precision_score(y, p))

T = pd.DataFrame(rows)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 50)
print(T.round(3).T.to_string(header=list(T["model"]), index=True) if len(T) else "")
T.round(4).to_csv(a.out + "_table.csv", index=False)
print("saved", a.out + "_table.csv")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.5))
    for name, ((fpr, tpr, _), (pp, rr, _), auc, apv) in curves.items():
        ax[0].plot(fpr, tpr, label=f"{name} (AUROC {auc:.3f})")
        ax[1].plot(rr, pp, label=f"{name} (AP {apv:.3f})")
    ax[0].plot([0, 1], [0, 1], "k:", lw=.8)
    ax[0].set(xlabel="false positive rate", ylabel="true positive rate", title="ROC (repeat vs unique)")
    ax[1].set(xlabel="recall (repeat)", ylabel="precision (repeat)", title="Precision-recall")
    for x in ax:
        x.legend(fontsize=8)
        x.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(a.out + "_curves.png", dpi=150)
    print("saved", a.out + "_curves.png")
except ImportError:
    print("(matplotlib missing: curves skipped; run in the quast env)")
