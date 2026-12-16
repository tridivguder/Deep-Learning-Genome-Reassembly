"""calibration.py -- is the classifier's score a probability? Reliability, Brier, ECE, and cross-fitted isotonic calibration.
Calibration of fold f uses isotonic regression fitted on the OTHER folds' held-out predictions (no label of fold f is used).
usage: python calibration.py --preds 21x=cv_results/graph_21x_cvs_base_preds.csv 42x=cv_results_42x70/graph_42x_cvs_base_preds.csv [--out calib]
"""
import argparse, os
import numpy as np, pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

def ece(p, y, bins=10):
    b = np.minimum((p * bins).astype(int), bins - 1); e = 0.0
    for i in range(bins):
        m = b == i
        if m.any(): e += m.mean() * abs(p[m].mean() - y[m].mean())
    return e

def rel_table(p, y, bins=10):
    b = np.minimum((p * bins).astype(int), bins - 1); rows = []
    for i in range(bins):
        m = b == i
        if m.any(): rows.append((f"{i/bins:.1f}-{(i+1)/bins:.1f}", int(m.sum()), p[m].mean(), y[m].mean()))
    return rows

def thr_for_precision(p, y, target):
    """smallest raw score threshold at which precision (repeat) among flagged >= target"""
    o = np.argsort(-p); ps, ys = p[o], y[o]
    prec = np.cumsum(ys) / np.arange(1, len(ys) + 1)
    ok = np.where(prec >= target)[0]
    return float(ps[ok[-1]]) if len(ok) else float("nan")

ap = argparse.ArgumentParser()
ap.add_argument("--preds", nargs="+", required=True, help="name=path ...")
ap.add_argument("--out", default="calib")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
summ = []
for item in a.preds:
    name, path = item.split("=", 1)
    d = pd.read_csv(path); d = d[(d.label >= 0) & (d.fold >= 0)].reset_index(drop=True)
    p, y, f = d.prob.values, d.label.values.astype(int), d.fold.values.astype(int)
    cal = np.zeros_like(p)
    for k in np.unique(f):
        tr = f != k
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p[tr], y[tr])
        cal[f == k] = iso.predict(p[f == k])
    print(f"\n=== {name}: {len(d):,} labelled held-out nodes, repeat share {y.mean():.3f}, AUROC {roc_auc_score(y, p):.3f}")
    print(f"raw score:   Brier {brier_score_loss(y, p):.4f}  ECE {ece(p, y):.4f}")
    print(f"isotonic CF: Brier {brier_score_loss(y, cal):.4f}  ECE {ece(cal, y):.4f}   (AUROC {roc_auc_score(y, cal):.3f}, ties only)")
    print("reliability of the RAW score (bin, n, mean score, observed repeat share):")
    for r in rel_table(p, y): print(f"  {r[0]}  n={r[1]:>8,}  score {r[2]:.3f}  observed {r[3]:.3f}")
    per_fold = [(int(k), ece(p[f == k], y[f == k])) for k in np.unique(f)]
    print("per-fold raw ECE: " + "  ".join(f"f{k}:{e:.3f}" for k, e in per_fold))
    print("raw threshold that gives repeat precision >= target among flagged nodes:")
    for t in (0.8, 0.9, 0.95):
        print(f"  precision {t}: score >= {thr_for_precision(p, y, t):.3f}")
    pd.DataFrame({"id": d.id, "prob_raw": p, "prob_cal": cal, "label": y, "fold": f}).to_csv(f"{a.out}/{name}_calibrated.csv", index=False)
    summ.append((name, brier_score_loss(y, p), brier_score_loss(y, cal), ece(p, y), ece(cal, y)))
print("\nsummary: name, Brier raw, Brier cal, ECE raw, ECE cal")
for s in summ: print("  %s  %.4f  %.4f  %.4f  %.4f" % s)
