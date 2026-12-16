"""ceiling_diagnostics.py -- why is the classifier flat 21x -> 42x?  Three read-outs, all on the fixed split / held-out predictions.
 1. recall by label source / repeat family / length (from the CV held-out preds + nodes_labels.csv)
 2. learning curve: gradient boosting on the 7 base features, 10/25/50/100% of the training nodes
 3. the same with richer label-free features (neighbour coverage/length/degree aggregates, flow balance)
usage: python ceiling_diagnostics.py --graph-dir graph_42x_cov70 --preds cv_results_42x70/graph_42x_cvs_base_preds.csv
"""
import argparse, os
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import matthews_corrcoef, roc_auc_score

ap = argparse.ArgumentParser()
ap.add_argument("--graph-dir", required=True); ap.add_argument("--preds", required=True)
ap.add_argument("--thr", type=float, default=0.5)
a = ap.parse_args()
F = pd.read_csv(os.path.join(a.graph_dir, "nodes_features.csv"))
L = pd.read_csv(os.path.join(a.graph_dir, "nodes_labels.csv"), low_memory=False).set_index("id").loc[F["id"].values].reset_index()
P = pd.read_csv(a.preds).set_index("id").loc[F["id"].values].reset_index()
BASE = ["len_log", "kc_log", "cov_log", "gc", "deg_left", "deg_right", "deg_total"]

# ---------- 1. where does the classifier fail? ----------
ok = (L.label.values >= 0) & (P.fold.values >= 0)
d = pd.DataFrame({"y": L.label.values, "src": L.label_src.values, "fam": L.rep_family.fillna("").astype(str).values,
                  "len": np.expm1(F.len_log.values) if F.len_log.max() < 20 else F.len_log.values, "p": P.prob.values})[ok]
print(f"=== 1. held-out predictions, {len(d):,} labelled nodes, threshold {a.thr}")
for s, g in d.groupby("src"):
    print(f"  label_src {s:<18} n={len(g):>8,}  flagged as repeat: {np.mean(g.p >= a.thr)*100:5.1f}%   mean score {g.p.mean():.3f}")
uni = d[d.y == 0]
for s in ("multi_hit", "rmsk"):
    g = pd.concat([uni, d[d.src == s]])
    print(f"  AUROC {s} vs unique: {roc_auc_score(g.y, g.p):.3f}")
rep = d[d.y == 1]
print("  repeat recall by family (top 12 by count):")
for f_, g in sorted(rep.groupby("fam"), key=lambda kv: -len(kv[1]))[:12]:
    print(f"    {(f_ or '(none)'):<22} n={len(g):>7,}  recall {np.mean(g.p >= a.thr)*100:5.1f}%")
bins = [0, 64, 100, 150, 250, 500, 1e9]
print("  repeat recall / unique specificity by unitig length:")
for lo, hi in zip(bins[:-1], bins[1:]):
    g = d[(d.len >= lo) & (d.len < hi)]
    if len(g):
        r = g[g.y == 1]; u = g[g.y == 0]
        print(f"    {lo:>5}-{hi if hi < 1e8 else 'inf':<5} n={len(g):>7,}  repeat recall {np.mean(r.p >= a.thr)*100:5.1f}%  unique spec {np.mean(u.p < a.thr)*100:5.1f}%")

# ---------- features ----------
E = pd.read_csv(os.path.join(a.graph_dir, "edges.csv"))
idx = pd.Series(np.arange(len(F)), index=F["id"].values)
u, v = idx.loc[E.u.values].values, idx.loc[E.v.values].values
src, dst = np.concatenate([u, v]), np.concatenate([v, u])
X = F[BASE].copy()
for col in ("cov_log", "len_log", "deg_total"):
    g = pd.DataFrame({"s": src, "x": F[col].values[dst]}).groupby("s").x.agg(["mean", "max", "min"])
    for k in ("mean", "max", "min"):
        X[f"nb_{col}_{k}"] = g[k].reindex(np.arange(len(F))).values
X["n_nb"] = np.bincount(src, minlength=len(F))
cov = np.expm1(F.cov_log.values) if F.cov_log.max() < 20 else F.cov_log.values
nbsum = pd.Series(cov[dst]).groupby(src).sum().reindex(np.arange(len(F))).values
X["flow_ratio"] = np.log1p(cov) - np.log1p(np.nan_to_num(nbsum))      # own coverage vs the sum of neighbours' (flow balance)
X["cov_minus_nbmean"] = F.cov_log.values - X["nb_cov_log_mean"].values
X = X.fillna(0.0)
RICH = list(X.columns)

# ---------- 2/3. learning curves ----------
sp, y = L.split.values, L.label.values
tr_all = np.where((y >= 0) & (sp == 0))[0]; te = np.where((y >= 0) & (sp == 2))[0]
rng = np.random.default_rng(0)
print(f"\n=== 2/3. gradient boosting, fixed split: train {len(tr_all):,}, test {len(te):,}  (GraphSAGE reference: MCC 0.579, AUROC 0.901)")
def fit_eval(cols, frac):
    tr = rng.choice(tr_all, size=int(frac * len(tr_all)), replace=False)
    w = np.where(y[tr] == 1, 0.5 / y[tr].mean(), 0.5 / (1 - y[tr].mean()))          # balanced, like the GNN
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=0).fit(X.iloc[tr][cols], y[tr], sample_weight=w)
    pr = m.predict_proba(X.iloc[te][cols])[:, 1]
    return matthews_corrcoef(y[te], pr >= 0.5), roc_auc_score(y[te], pr)
print("  train share |  7 base features: MCC  AUROC |  base + neighbour/flow features: MCC  AUROC")
for frac in (0.1, 0.25, 0.5, 1.0):
    b = fit_eval(BASE, frac); r = fit_eval(RICH, frac)
    print(f"     {frac*100:>4.0f}%    |              {b[0]:.3f}  {b[1]:.3f}    |                             {r[0]:.3f}  {r[1]:.3f}")
