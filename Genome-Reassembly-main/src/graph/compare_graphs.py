"""
compare_graphs.py -- why does the repeat classifier differ between graphs (7x / 21x / 42x)? No training, CPU only.
For each graph folder (nodes_features.csv, nodes_labels.csv): the labelled set (label 0/1 with a reference position),
its repeat share and label sources, medians of each feature by class, and the AUROC of each SINGLE feature as a
repeat score (0.5 = no information, direction shown by the sign: > 0.5 higher value = more repeat-like).
Usage: python compare_graphs.py graph_7x_cov70 graph_21x graph_42x
"""
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

feats = ["length", "kc_log", "cov_log", "gc", "deg_left", "deg_right", "deg_total"]
rows, mix = {}, {}
for g in sys.argv[1:]:
    F = pd.read_csv(f"{g}/nodes_features.csv")
    L = pd.read_csv(f"{g}/nodes_labels.csv", low_memory=False)
    M = F.merge(L, on="id")
    M = M[(M.label.isin([0, 1])) & (M.ref_pos >= 0)]
    y = (M.label == 1).values
    print(f"\n===== {g}: {len(M):,} labelled, repeat share {100 * y.mean():.1f}%  (nodes {len(F):,}, long >= 64 bp: {(F.length >= 64).sum():,})")
    print("label sources:", M.label_src.value_counts().to_dict())
    for f in feats:
        a = roc_auc_score(y, M[f].values)
        rows.setdefault(f, {})[g] = a
        mix.setdefault(f"median {f} (unique / repeat)", {})[g] = f"{np.median(M[f][~y]):.2f} / {np.median(M[f][y]):.2f}"
print("\nSingle-feature AUROC for 'repeat' (0.5 = nothing; below 0.5 = lower value is more repeat-like):")
print(pd.DataFrame(rows).T.round(3).to_string())
print("\nMedians by class:")
print(pd.DataFrame(mix).T.to_string())
