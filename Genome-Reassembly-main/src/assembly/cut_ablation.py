"""cut_ablation.py -- which feature groups does the breakpoint classifier need?  Reads candidates_scored.csv (from cut_ml.py), re-runs the
grouped 5-fold CV for feature subsets, prints AUROC / AP and, for the full model, the classification panel (accuracy, precision, recall, F1,
MCC, ROC-AUC, confusion matrix) at a few thresholds.   usage: python cut_ablation.py --cand assembly_break_ml2/candidates_scored.csv
Optional --out table.csv also writes the A4 ablation table (feature set, seed mean +/- sd of AUROC and AP; sd is np.std, ddof=0,
exactly as printed; seeds are 0..--seeds-1). Without --out the stdout and behaviour are unchanged."""
import argparse
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (roc_auc_score, average_precision_score, accuracy_score, precision_score, recall_score, f1_score,
                             matthews_corrcoef, confusion_matrix, balanced_accuracy_score)
ap = argparse.ArgumentParser(); ap.add_argument("--cand", required=True); ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--out", default="", help="optional CSV for the ablation table (default: stdout only)"); a = ap.parse_args()
C = pd.read_csv(a.cand); C = C[C.label >= 0].reset_index(drop=True)
SUP = ["nwin", "cmin", "cmean", "nzero", "nle1", "lmed", "rmed", "cmed_contig", "flank_min", "flank_ratio", "flank_asym", "rel_to_contig"]
POS = ["dist_end", "length", "multi"]
REP = [c for c in C.columns if c.startswith(("L_", "R_", "rep_"))]
GC = [c for c in REP if c.endswith("gc")]
sets = {"all features": SUP + POS + REP, "support profile only": SUP, "support + position": SUP + POS, "support + repeat-likeness": SUP + REP,
        "repeat-likeness only": REP, "position only": POS, "all minus GC": SUP + POS + [c for c in REP if c not in GC]}
y, g = C.label.values, C.group.values
def cv(cols, seed):
    p = np.zeros(len(C)); X = C[cols].astype(np.float32)
    for f in range(5):
        tr, te = np.where(g != f)[0], np.where(g == f)[0]
        wt = np.where(y[tr] == 1, min(20.0, (y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1)), 1.0)
        p[te] = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, random_state=seed).fit(X.iloc[tr], y[tr], sample_weight=wt).predict_proba(X.iloc[te])[:, 1]
    return p
print(f"{len(C):,} labelled candidates, {int(y.sum()):,} positives ({y.mean() * 100:.1f}%)")
print(f"{'feature set':<30} {'AUROC':>14} {'AP':>14}")
full = None; rows = []
for name, cols in sets.items():
    ps = [cv(cols, s) for s in range(a.seeds)]
    au = [roc_auc_score(y, p) for p in ps]; apv = [average_precision_score(y, p) for p in ps]
    print(f"{name:<30} {np.mean(au):.3f} +/- {np.std(au):.3f}  {np.mean(apv):.3f} +/- {np.std(apv):.3f}")
    if name == "all features": full = ps[0]
    rows.append({"feature_set": name, "n_features": len(cols), "n_seeds": a.seeds, "seeds": " ".join(map(str, range(a.seeds))),
                 "AUROC_mean": np.mean(au), "AUROC_sd": np.std(au), "AP_mean": np.mean(apv), "AP_sd": np.std(apv),
                 "AUROC_per_seed": " ".join(f"{v:.4f}" for v in au), "AP_per_seed": " ".join(f"{v:.4f}" for v in apv),
                 "n_candidates": len(C), "n_positive": int(y.sum())})
if a.out:
    import os; os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out, index=False, float_format="%.4f")
print("\nfull model, classification panel (positive = true breakpoint within 100 bp; majority-class accuracy %.3f):" % (1 - y.mean()))
for t in (0.2, 0.3, 0.5, 0.7):
    pr = (full >= t).astype(int); tn, fp, fn, tp = confusion_matrix(y, pr).ravel()
    print(f"  thr {t}: acc {accuracy_score(y, pr):.3f}  bal.acc {balanced_accuracy_score(y, pr):.3f}  precision {precision_score(y, pr):.3f}  recall {recall_score(y, pr):.3f}  "
          f"F1 {f1_score(y, pr):.3f}  MCC {matthews_corrcoef(y, pr):.3f}  ROC-AUC {roc_auc_score(y, full):.3f}   [[TN {tn} FP {fp}] [FN {fn} TP {tp}]]")
