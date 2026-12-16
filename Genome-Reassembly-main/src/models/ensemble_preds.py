"""soft-vote (average) the held-out probabilities of several prediction CSVs -> one preds CSV, with the metric panel.
usage: python ensemble_preds.py out.csv in1.csv in2.csv ..."""
import sys, pandas as pd, numpy as np
from sklearn.metrics import roc_auc_score, matthews_corrcoef, accuracy_score, balanced_accuracy_score, f1_score
out, ins = sys.argv[1], sys.argv[2:]
ds = [pd.read_csv(p) for p in ins]
for d in ds[1:]: assert (d.id.values == ds[0].id.values).all()
e = ds[0].copy(); e["prob"] = np.stack([d.prob.values for d in ds]).mean(0); e.to_csv(out, index=False)
m = (e.label.values >= 0) & (e.fold.values >= 0)
def row(name, p):
    y = e.label.values[m]; pr = (p[m] >= 0.5).astype(int)
    print(f"{name:<28} acc {accuracy_score(y, pr):.4f}  bal.acc {balanced_accuracy_score(y, pr):.4f}  F1(repeat) {f1_score(y, pr):.4f}  MCC {matthews_corrcoef(y, pr):.4f}  AUROC {roc_auc_score(y, p[m]):.4f}")
for p, d in zip(ins, ds): row(p.split('/')[-1][:28], d.prob.values)
row("SOFT VOTE (mean)", e.prob.values)
