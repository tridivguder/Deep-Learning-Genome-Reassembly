"""Does a NEW information source help the node classifier?  Gradient boosting on the fixed split with
   (a) base + neighbour/flow features (the 0.563 reference)  vs  (b) the same + per-node read-support summaries of its links.
Read support (reads crossing each junction) is label-free and independent of coverage averages and of the graph shape.
usage: python support_features_gbm.py --graph-dir graph_42x_cov70 --support link_support_42x.csv [--split val]

WARNING: EXPLORATORY ONLY.  By default this compares several feature sets on the fixed TEST split (split == 2), so picking the best
row here is test-set selection.  Make feature-set choices with --split val (evaluates on split == 1; training is unchanged, split == 0),
and use the block-CV numbers from gbm_cv_preds.py (its _summary.json) for anything that is reported.
The reference numbers printed (GraphSAGE MCC 0.579 / AUROC 0.901, and the 0.563 GBM reference above) are HARD-CODED constants copied
from earlier runs, not computed here."""
import argparse, os, sys
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import matthews_corrcoef, roc_auc_score, accuracy_score, balanced_accuracy_score

ap = argparse.ArgumentParser(); ap.add_argument("--graph-dir", required=True); ap.add_argument("--support", required=True); ap.add_argument("--extra", default="", help="CSV id + extra node features (e.g. homology_42x.csv)")
ap.add_argument("--split", choices=["test", "val"], default="test",
                help="which fixed split to evaluate on: test (split 2, the original behaviour; exploratory) or val (split 1, for feature-set selection)")
a = ap.parse_args()
F = pd.read_csv(os.path.join(a.graph_dir, "nodes_features.csv"))
L = pd.read_csv(os.path.join(a.graph_dir, "nodes_labels.csv"), low_memory=False).set_index("id").loc[F["id"].values].reset_index()
E = pd.read_csv(os.path.join(a.graph_dir, "edges.csv"))
idx = pd.Series(np.arange(len(F)), index=F["id"].values)
BASE = ["len_log", "kc_log", "cov_log", "gc", "deg_left", "deg_right", "deg_total"]
u, v = idx.loc[E.u.values].values, idx.loc[E.v.values].values
src, dst = np.concatenate([u, v]), np.concatenate([v, u])
X = F[BASE].copy()
for col in ("cov_log", "len_log", "deg_total"):
    g = pd.DataFrame({"s": src, "x": F[col].values[dst]}).groupby("s").x.agg(["mean", "max", "min"])
    for k in ("mean", "max", "min"): X[f"nb_{col}_{k}"] = g[k].reindex(np.arange(len(F))).values
X["n_nb"] = np.bincount(src, minlength=len(F))
cov = np.expm1(F.cov_log.values)
nbsum = pd.Series(cov[dst]).groupby(src).sum().reindex(np.arange(len(F))).values
X["flow_ratio"] = np.log1p(cov) - np.log1p(np.nan_to_num(nbsum)); X["cov_minus_nbmean"] = F.cov_log.values - X["nb_cov_log_mean"].values
X = X.fillna(0.0); RICH = list(X.columns)

S = pd.read_csv(a.support, usecols=["a", "b", "c32", "support_ratio"])
s_ = np.concatenate([idx.loc[S.a.values].values, idx.loc[S.b.values].values])
c = np.concatenate([S.c32.values, S.c32.values]); r = np.concatenate([S.support_ratio.values, S.support_ratio.values])
g = pd.DataFrame({"s": s_, "c": c, "r": r, "z": (c == 0).astype(float)}).groupby("s")
agg = pd.DataFrame({"sup_c_min": g.c.min(), "sup_c_mean": g.c.mean(), "sup_c_max": g.c.max(), "sup_ratio_min": g.r.min(),
                    "sup_ratio_mean": g.r.mean(), "sup_zero_frac": g.z.mean(), "sup_zero_n": g.z.sum()}).reindex(np.arange(len(F)))
agg["sup_c_min_log"] = np.log1p(agg.sup_c_min); agg["sup_c_max_log"] = np.log1p(agg.sup_c_max)
agg = agg.fillna(0.0)
for k in agg.columns: X[k] = agg[k].values
SUP = list(agg.columns)

EXTRA = []
if a.extra:
    H = pd.read_csv(a.extra).set_index("id").reindex(F["id"].values).fillna(0.0)
    for k in H.columns: X[k] = H[k].values
    EXTRA = list(H.columns)

y, sp = L.label.values, L.split.values
EVAL_SPLIT = 2 if a.split == "test" else 1
tr = np.where((y >= 0) & (sp == 0))[0]; te = np.where((y >= 0) & (sp == EVAL_SPLIT))[0]
w = np.where(y[tr] == 1, 0.5 / y[tr].mean(), 0.5 / (1 - y[tr].mean()))
if a.split == "test":
    print(f"fixed split: train {len(tr):,}, test {len(te):,};  GraphSAGE reference MCC 0.579, AUROC 0.901 (hard-coded reference values from an earlier run, not computed here)")
    print("WARNING: exploratory comparison on the fixed TEST split; choose feature sets with --split val and report gbm_cv_preds.py block-CV numbers", file=sys.stderr)
else:
    print(f"fixed split: train {len(tr):,}, VALIDATION (split 1) {len(te):,};  rows below are validation metrics (the hard-coded GraphSAGE reference 0.579 is a TEST-split number and is not comparable)")
runs = [("base + neighbour/flow", RICH), ("  + read-support summaries", RICH + SUP), ("base + support only", BASE + SUP)]
if EXTRA:
    runs += [("  + homology features", RICH + EXTRA), ("  + homology + support", RICH + SUP + EXTRA), ("base + homology only", BASE + EXTRA)]
for name, cols in runs:
    m = HistGradientBoostingClassifier(max_iter=300, random_state=0).fit(X.iloc[tr][cols], y[tr], sample_weight=w)
    p = m.predict_proba(X.iloc[te][cols])[:, 1]; pr = (p >= 0.5).astype(int)
    print(f"{name:<28} acc {accuracy_score(y[te], pr):.3f}  bal.acc {balanced_accuracy_score(y[te], pr):.3f}  MCC {matthews_corrcoef(y[te], pr):.3f}  AUROC {roc_auc_score(y[te], p):.3f}")
